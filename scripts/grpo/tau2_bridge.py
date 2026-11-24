"""tau2 (airline/retail/telecom) -> TRL AsyncGRPO bridge.

One TRL "rollout" is one full tau2 task of the active domain:
  * policy turns are sampled through the base AsyncRolloutLoop.generate_one_turn
    (rollout vLLM, LoRA-aware model name, per-turn logprobs for GRPO),
  * the tau2 environment, frozen user simulator and db_check run in-process
    via tau2-bench (user-sim litellm calls go to the rollout vLLM),
  * reward = tau2 db_check (0/1) + FORMAT_REWARD_WEIGHT * (no format errors).

Everything here is module-level so the spawned rollout worker can pickle it.
No lambdas/closures, no GPU access in this module.
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import re
import sys
import traceback
import uuid
import zlib
from concurrent.futures import ThreadPoolExecutor

try:
    from trl import AsyncGRPOTrainer, AsyncRolloutLoop, Rollout, TurnRecord
except ImportError:
    from trl.trainer.async_grpo_trainer import (
        AsyncGRPOTrainer,
        AsyncRolloutLoop,
        Rollout,
        TurnRecord,
    )

from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.registry import registry as tau2_registry
from tau2.run import load_tasks

FORMAT_REWARD_WEIGHT = 0.1
# Shaping weights on tau2's own per-check results (see generate_one).
ACT_REWARD_WEIGHT = float(os.environ.get("TAU2_ACT_WEIGHT", "0.2"))
NL_REWARD_WEIGHT = float(os.environ.get("TAU2_NL_WEIGHT", "0.1"))
# Which tau2 domain this process trains/probes. Each domain ships its own
# environment, tools, policy and evaluator; nothing else in the bridge is
# domain-specific (the user simulator gets env.get_user_tools(), which is
# populated for retail/telecom and empty for airline).
DOMAIN = os.environ.get("TAU2_DOMAIN", "airline")
TASK_MARKER = "tau2-%s-task-" % DOMAIN
USER_SIM_NAME = "user_simulator"


def get_environment(*args, **kwargs):
    """The active domain's tau2 environment (TAU2_DOMAIN)."""
    import importlib
    mod = importlib.import_module("tau2.domains.%s.environment" % DOMAIN)
    return mod.get_environment(*args, **kwargs)


def _install_vllm_compat_patches():
    """TRL 1.18 assumes a vLLM >= 0.28 rollout server; this box is pinned to 0.10.2.

    Two gaps matter at trainer construction / weight sync:
      * vLLM 0.10.2 answers /server_info with the config *repr* in a single
        string, while TRL indexes it as a nested dict (`lora_config`,
        `parallel_config`). We synthesize the fields it reads from the flags
        the rollout server is launched with (see start_rollout_vllm.sh).
      * /pause and /resume only exist from vLLM 0.11 on; make them no-ops.
    Everything else the trainer uses (/v1/completions with token ids and
    logprobs, /v1/load_lora_adapter, /version, /v1/models) exists in 0.10.2.
    """
    try:
        from trl.generation.async_vllm_client import AsyncVLLMClient
    except Exception:
        return
    if getattr(AsyncVLLMClient, "_tau2_compat", False):
        return

    def _synthetic_info():
        return {
            "lora_config": {
                "max_lora_rank": int(os.environ.get("ROLLOUT_MAX_LORA_RANK", "32")),
                "max_loras": int(os.environ.get("ROLLOUT_MAX_LORAS", "6")),
            },
            "parallel_config": {"data_parallel_size": 1},
            "model_config": {"dtype": "torch.bfloat16"},
        }

    _orig_get_server_info = AsyncVLLMClient.get_server_info

    def get_server_info(self):
        try:
            info = _orig_get_server_info(self)
        except Exception:
            return _synthetic_info()
        if isinstance(info, dict) and isinstance(info.get("parallel_config"), dict):
            return info
        return _synthetic_info()

    AsyncVLLMClient.get_server_info = get_server_info

    for _name in ("pause", "resume"):
        _orig = getattr(AsyncVLLMClient, _name, None)
        if _orig is None:
            continue

        def _lenient(self, *args, _orig=_orig, **kwargs):
            try:
                return _orig(self, *args, **kwargs)
            except Exception:
                return None

        setattr(AsyncVLLMClient, _name, _lenient)

    AsyncVLLMClient._tau2_compat = True


_install_vllm_compat_patches()


def _install_tree_attention_torch():
    """Register a torch SDPA implementation of TRL's ``tree_fa3`` attention.

    AsyncGRPO hardcodes tree packing and builds the model with
    ``attn_implementation="tree_fa3"``, whose real implementation is the
    FlashAttention-3 varlen kernel fetched through HF ``kernels``. Every
    ``kernels-community`` flash-attn build refuses this box (torch 2.8 needs
    >= 2.9 for FA3 and >= 2.10 for FA2; FA3 ships no Ada kernels anyway), so
    training dies at the first forward with ``ModuleNotFoundError: kernels``.

    The semantics are simple enough to reproduce exactly:
      * the packed K/V pool holds the trie's unique tokens;
      * segment i's queries are packed positions ``[cu_q[i], cu_q[i+1])`` and
        its keys are its root-to-segment path,
        ``tree_kv_index[cu_k[i]:cu_k[i+1]]``;
      * FA aligns the causal mask bottom-right, so query j of a segment sees
        the first ``Lk - Lq + j + 1`` keys of its path.

    We build that as a boolean mask over the whole K/V pool (a scatter, so no
    per-segment K/V copy is kept for backward) and call the memory-efficient
    SDPA kernel: it takes a bool mask but needs query and key head counts to
    match, so GQA heads are repeated once per forward.
    Set TAU2_TREE_ATTN=fa3 to keep TRL's kernel instead.
    """
    try:
        import torch
        import torch.nn.functional as F
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from trl.trainer import async_grpo_trainer as agt
    except Exception:
        return
    if getattr(agt, "_tau2_torch_tree", False):
        return
    if os.environ.get("TAU2_TREE_ATTN", "torch") == "fa3":
        return

    def tree_attention(module, query, key, value, attention_mask,
                       tree_kv_index, tree_cu_seqlens_q, tree_cu_seqlens_k,
                       tree_max_seqlen_q=None, tree_max_seqlen_k=None,
                       scaling=None, sliding_window=None, softcap=None, **kwargs):
        if sliding_window or softcap:
            raise NotImplementedError("tau2 tree attention: window/softcap unsupported")
        q = query.transpose(1, 2)[0].contiguous()   # [N, Hq, D]
        k = key.transpose(1, 2)[0].contiguous()     # [N, Hkv, D]
        v = value.transpose(1, 2)[0].contiguous()
        if q.shape[1] != k.shape[1]:
            rep = q.shape[1] // k.shape[1]
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        q = q.transpose(0, 1).unsqueeze(0)          # [1, H, N, D]
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        n_pool = k.shape[2]
        idx = tree_kv_index.to(q.device)
        cu_q = tree_cu_seqlens_q
        cu_k = tree_cu_seqlens_k
        if idx.dim() > 1:          # [1, K] from the raw collator row
            idx = idx[0]
        if cu_q.dim() > 1:         # [1, S+1]; TRL's unpad_tree normally strips this
            cu_q = cu_q[0]
        if cu_k.dim() > 1:
            cu_k = cu_k[0]
        cu_q = cu_q.tolist()
        cu_k = cu_k.tolist()
        pieces = []
        for i in range(len(cu_q) - 1):
            qs, qe = cu_q[i], cu_q[i + 1]
            ks, ke = cu_k[i], cu_k[i + 1]
            lq, lk = qe - qs, ke - ks
            if lq <= 0:
                continue
            path = idx[ks:ke]
            allowed = (torch.arange(lk, device=q.device).unsqueeze(0)
                       <= (lk - lq) + torch.arange(lq, device=q.device).unsqueeze(1))
            mask = torch.zeros(lq, n_pool, dtype=torch.bool, device=q.device)
            mask[:, path] = allowed
            qi = q[:, :, qs:qe].contiguous()
            try:
                with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                    oi = F.scaled_dot_product_attention(qi, k, v, attn_mask=mask, scale=scaling)
            except Exception:
                oi = F.scaled_dot_product_attention(qi, k, v, attn_mask=mask, scale=scaling)
            pieces.append(oi)
        if not pieces:
            raise RuntimeError("tau2 tree attention: no segments in tree_cu_seqlens_q=%r" % (cu_q,))
        out = torch.cat(pieces, dim=2)              # segments tile the packed order
        return out.transpose(1, 2), None

    agt.tree_attention = tree_attention
    agt.register_tree_attention()
    agt._tau2_torch_tree = True


_install_tree_attention_torch()

# Tool-call tag literals are assembled from parts at runtime. A raw closing
# tag in this source would break the XML framing of the tooling that ships the
# file, so do NOT collapse these into single string literals.
_P = "param" + "eter"
_FN = "func" + "tion"
_TC = "tool" + "_call"
_FN_OPEN = "<" + _FN + "="
_FN_CLOSE = "</" + _FN + ">"
_TC_OPEN = "<" + _TC + ">"
_TC_CLOSE = "</" + _TC + ">"
_P_OPEN = "<" + _P + "="
_P_CLOSE = "</" + _P + ">"

_TOOL_CALL_BLOCK_RE = re.compile(
    re.escape(_TC_OPEN) + r"(.*?)" + re.escape(_TC_CLOSE), re.DOTALL)
_QWEN_FUNC_RE = re.compile(
    re.escape(_FN_OPEN) + r"([^>\s]+)>(.*?)" + re.escape(_FN_CLOSE), re.DOTALL)
_QWEN_PARAM_RE = re.compile(
    re.escape(_P_OPEN) + r"([^>]+)>(.*?)" + re.escape(_P_CLOSE), re.DOTALL)


def _new_call_id():
    return "call_" + uuid.uuid4().hex[:12]


def _coerce_arg(value):
    try:
        return json.loads(value)
    except Exception:
        return value


def _model_fields(cls):
    if dataclasses.is_dataclass(cls):
        return {f.name for f in dataclasses.fields(cls)}
    return set(getattr(cls, "model_fields", {}) or {})


def _make_tool_call(name, arguments):
    kwargs = {"id": _new_call_id(), "name": name, "arguments": arguments}
    if "requestor" in _model_fields(ToolCall):
        kwargs["requestor"] = "assistant"
    return ToolCall(**kwargs)


def _make_assistant(content, tool_calls):
    try:
        return AssistantMessage(role="assistant", content=content, tool_calls=tool_calls)
    except TypeError:
        return AssistantMessage(content=content, tool_calls=tool_calls)


def _looks_like_tool_attempt(text):
    # The policy (Qwen3-8B, served with the vLLM tool-call parser) emits
    # tool_call JSON blocks; the legacy function-tag form is a defensive
    # fallback. vLLM /v1/completions returns raw text, so we parse it here.
    return _TC_OPEN in text or _FN_OPEN in text


def _parse_policy_text(text):
    """Return (content, tool_calls). tool_calls is None for a plain message."""
    if _TC_OPEN in text:
        calls = []
        for m in _TOOL_CALL_BLOCK_RE.findall(text):
            try:
                data = json.loads(m.strip())
                args = data.get("arguments", {})
                if not isinstance(args, dict):
                    args = json.loads(args) if isinstance(args, str) else {"value": args}
                calls.append(_make_tool_call(data.get("name", ""), args))
            except Exception:
                pass
        content = _TOOL_CALL_BLOCK_RE.sub("", text).strip()
        return (content or None), (calls or None)

    if _FN_OPEN in text:
        calls = []
        fm = _QWEN_FUNC_RE.search(text)
        if fm:
            args = {}
            for pname, pval in _QWEN_PARAM_RE.findall(fm.group(2)):
                args[pname.strip()] = _coerce_arg(pval.strip())
            calls.append(_make_tool_call(fm.group(1), args))
        content = _QWEN_FUNC_RE.sub("", text).strip()
        return (content or None), (calls or None)

    return (text.strip() or None), None


def _tau2_messages_to_chat(messages):
    role_map = {"system": "system", "user": "user", "assistant": "assistant",
                "tool": "tool", "observation": "user"}
    out = []
    for m in messages:
        role = getattr(m, "role", None)
        if role is None:
            continue
        r = role_map.get(role, role)
        content = getattr(m, "content", None)
        entry = {"role": r, "content": content if content is not None else ""}
        tc = getattr(m, "tool_calls", None)
        if tc and r == "assistant":
            otc = []
            for c in tc:
                otc.append({
                    "type": "function",
                    "function": {"name": c.name,
                                 "arguments": json.dumps(c.arguments, ensure_ascii=False)},
                })
            entry["tool_calls"] = otc
            if not entry["content"]:
                entry["content"] = None
        out.append(entry)
    return out


def _to_chat(messages):
    try:
        from tau2.utils.llm_utils import to_litellm_messages
        return to_litellm_messages(messages)
    except Exception:
        return _tau2_messages_to_chat(messages)


def _history_to_completion(agent):
    state = getattr(agent, "_last_state", None)
    msgs = getattr(state, "messages", None) or []
    out = []
    for m in msgs:
        role = getattr(m, "role", None)
        content = getattr(m, "content", None)
        if role in ("assistant", "user") and content:
            out.append({"role": role, "content": str(content)})
    if not out:
        out = [{"role": "assistant", "content": ""}]
    return out


class GRPOLLMAgent(LLMAgent):
    """tau2 LLMAgent whose policy turns are sampled via the TRL rollout loop.

    The ``llm``/``llm_args`` args satisfy the tau2 LLMAgent interface but are
    never used: every turn is served by the rollout vLLM through
    ``loop.generate_one_turn`` (LoRA-aware model name, per-turn logprobs).
    ``eloop`` is the rollout worker's running asyncio loop; this agent is
    always called from a worker thread.
    """

    def __init__(self, tools, domain_policy, llm, llm_args, loop, eloop):
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args)
        self._loop_ref = loop
        self._eloop = eloop
        self.format_errors = 0
        self.tool_call_count = 0
        self.turns = []
        self._last_state = None
        # Room left for MAX_COMPLETION_LENGTH inside the rollout server's
        # max_model_len (16384 -> 14336 usable input).
        self._prompt_budget = int(os.environ.get("TAU2_MAX_PROMPT_TOKENS", "13000"))
        self._tool_schemas = []
        for t in tools or []:
            s = getattr(t, "openai_schema", None)
            if s is not None:
                self._tool_schemas.append(s)

    def _render_prompt(self, chat):
        tok = self._loop_ref.tokenizer
        kwargs = dict(getattr(self._loop_ref, "chat_template_kwargs", None) or {})

        def render(msgs):
            return list(tok.apply_chat_template(
                msgs, tools=self._tool_schemas or None,
                add_generation_prompt=True, tokenize=True, return_dict=False,
                **kwargs))

        ids = render(chat)
        budget = self._prompt_budget
        if len(ids) <= budget:
            return ids
        # Long episodes can outgrow the server's max_model_len - max_tokens
        # window (tau2's tool dumps are big JSON). A request past it 400s and
        # the whole rollout is lost, so keep the system prompt, the task's
        # first user turn and the most recent tail, dropping the oldest
        # middle messages (plus any tool results left leading the history).
        try:
            head = 0
            while head < len(chat) and chat[head].get("role") == "system":
                head += 1
            if head < len(chat) and chat[head].get("role") == "user":
                head += 1
            body = chat[head:]
            while body and len(ids) > budget:
                body = body[1:]
                while body and body[0].get("role") == "tool":
                    body = body[1:]
                trimmed = chat[:head] + body
                if len(trimmed) < 2:
                    break
                ids = render(trimmed)
            return ids
        except Exception:
            return ids

    def generate_next_message(self, message, state):
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        self._last_state = state

        chat = _to_chat(state.system_messages + state.messages)
        prompt_ids = self._render_prompt(chat)

        timeout = getattr(self._loop_ref.config, "vllm_server_timeout", 600) or 600
        fut = asyncio.run_coroutine_threadsafe(
            self._loop_ref.generate_one_turn(prompt_ids), self._eloop)
        turn = fut.result(timeout=timeout)
        self.turns.append(turn)

        text = self._loop_ref.tokenizer.decode(turn.output_ids, skip_special_tokens=True)
        looked = _looks_like_tool_attempt(text)
        content, tool_calls = _parse_policy_text(text)
        if looked and tool_calls is None:
            self.format_errors += 1
        elif tool_calls is not None:
            self.tool_call_count += len(tool_calls)

        am = _make_assistant(content, tool_calls)
        if getattr(am, "content", None) is None and not getattr(am, "tool_calls", None):
            # Degenerate turn: the policy emitted nothing parseable (typically
            # it opened a tool-call block and hit the completion budget before
            # closing it). tau2's validate() rejects an empty assistant
            # message, which dooms the whole rollout and costs its group a
            # sample, so carry the sampled text through (a placeholder when
            # even that is blank) and let the environment/user react to it.
            self.format_errors += 1
            am = _make_assistant(text.strip() or "(no response)", None)
        state.messages.append(am)
        return am, state


class Tau2RolloutLoop(AsyncRolloutLoop):
    """AsyncRolloutLoop where one rollout is one full tau2 task.

    The tau2 environment, frozen user simulator and db_check run in-process
    (tau2-bench is installed in the grpo env); the user simulator's litellm
    calls go to the rollout vLLM via OPENAI_BASE_URL in the process env.
    """

    def __init__(self, tasks=None, **kwargs):
        super().__init__(**kwargs)
        self._tasks = list(tasks or [])
        # Orchestrator.max_steps counts MESSAGE SENDS, not agent turns: each
        # policy turn plus each env tool response is one step. 8 steps cut a
        # rollout off after ~4 turns, so no task could ever complete (every
        # rollout scored db=0.0). 40 matches the n=8 baseline runner.
        self._max_steps = int(os.environ.get("TAU2_MAX_STEPS", "40"))
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, int(os.environ.get("TAU2_MAX_ROLLOUTS", "8"))))
        self._warned_prompts = set()

    def _warn_once(self, key, message):
        if key in self._warned_prompts:
            return
        self._warned_prompts.add(key)
        print("[tau2-loop] " + message, file=sys.stderr, flush=True)

    def _task_index_from_prompt(self, prompt, group_id):
        text = ""
        if isinstance(prompt, (list, tuple)):
            for m in prompt:
                if isinstance(m, dict):
                    text += str(m.get("content", ""))
        elif isinstance(prompt, dict):
            text = str(prompt.get("content", ""))
        else:
            text = str(prompt)
        idx = text.find(TASK_MARKER)
        if idx >= 0:
            m = re.match(r"\s*(\d+)", text[idx + len(TASK_MARKER):])
            if m:
                i = int(m.group(1))
                if 0 <= i < len(self._tasks):
                    return i
        ngen = max(1, int(getattr(self.config, "num_generations", 1)))
        row = group_id // ngen
        if 0 <= row < len(self._tasks):
            return row
        return None

    @staticmethod
    def _task_seed(index):
        return zlib.crc32(("tau2-%s-%d" % (DOMAIN, index)).encode()) % (2 ** 32)

    def _build_user(self, env, task):
        user_cls = tau2_registry.get_user_constructor(USER_SIM_NAME)
        sim_model = os.environ.get("TAU2_SIM_MODEL", "openai/qwen3.8-reasoner")
        sim_args = {"temperature": 0.0}
        if os.environ.get("TAU2_SIM_ENABLE_THINKING", "0") not in ("1", "true", "True"):
            # Qwen3 thinking blocks only burn sim tokens; the sim should just talk.
            sim_args["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        try:
            user_tools = env.get_user_tools()
        except Exception:
            user_tools = []
        instructions = getattr(task, "user_scenario", None)
        # mirrors tau2.run.run_task: instructions is passed as str(user_scenario)
        return user_cls(tools=user_tools, instructions=str(instructions),
                        llm=sim_model, llm_args=sim_args)

    def _run_sim_sync(self, task, index, eloop):
        env = get_environment()
        agent = GRPOLLMAgent(tools=env.get_tools(), domain_policy=env.get_policy(),
                             llm="grpo-policy", llm_args={}, loop=self, eloop=eloop)
        user = self._build_user(env, task)
        orchestrator = Orchestrator(domain=DOMAIN, agent=agent, user=user,
                                    environment=env, task=task,
                                    max_steps=self._max_steps, max_errors=10,
                                    seed=self._task_seed(index), solo_mode=False)
        return orchestrator.run(), agent

    async def generate_one(self, prompt, tools, group_id=0):
        index = self._task_index_from_prompt(prompt, group_id)
        if index is None:
            self._warn_once(
                repr(prompt),
                "no task for prompt %r (group_id=%s, %d tasks)"
                % (prompt, group_id, len(self._tasks)))
            return Rollout(completion=[], completion_ids=[], turns=[])
        task = self._tasks[index]
        eloop = asyncio.get_running_loop()
        try:
            sim, agent = await eloop.run_in_executor(
                self._executor, self._run_sim_sync, task, index, eloop)
        except Exception:
            # infra failure mid-sim: unscorable rollout, matches the
            # openenv harness "empty rollout" convention
            print("[tau2-loop] task %d failed:" % index, file=sys.stderr, flush=True)
            traceback.print_exc()
            return Rollout(completion=[], completion_ids=[], turns=[])
        try:
            reward_info = evaluate_simulation(simulation=sim, task=task,
                                              evaluation_type=EvaluationType.ALL,
                                              solo_mode=False, domain=DOMAIN)
            db_reward = float(reward_info.reward)
            # Graded shaping for cold-start GRPO: airline tasks are never
            # passed by the base model at temp 0.8 (n=8: 0/144), so a pure
            # 0/1+format reward gives uniform groups that TRL drops. Partial
            # credit from tau2's own check results differentiates rollouts on
            # the same task while the official reward stays dominant.
            acts = [float(c.action_reward) for c in (reward_info.action_checks or [])]
            nls = [1.0 if c.met else 0.0 for c in (reward_info.nl_assertions or [])]
            act_mean = sum(acts) / len(acts) if acts else 0.0
            nl_mean = sum(nls) / len(nls) if nls else 0.0
        except Exception:
            traceback.print_exc()
            db_reward, act_mean, nl_mean = 0.0, 0.0, 0.0
        fmt_ok = 1.0 if agent.format_errors == 0 else 0.0
        reward = (db_reward + ACT_REWARD_WEIGHT * act_mean
                  + NL_REWARD_WEIGHT * nl_mean + FORMAT_REWARD_WEIGHT * fmt_ok)
        completion_ids = [tid for t in agent.turns for tid in t.output_ids]
        print("[tau2-loop] task %d reward=%.3f db=%.2f act=%.2f nl=%.2f fmt=%d "
              "turns=%d tool_calls=%d ids=%d"
              % (index, reward, db_reward, act_mean, nl_mean, int(fmt_ok),
                 len(agent.turns), agent.tool_call_count, len(completion_ids)),
              file=sys.stderr, flush=True)
        return Rollout(completion=_history_to_completion(agent),
                       completion_ids=completion_ids, turns=agent.turns,
                       tool_call_count=agent.tool_call_count, tool_failure_count=0,
                       reward=reward)


class Tau2GRPOTrainer(AsyncGRPOTrainer):
    """AsyncGRPOTrainer wired to the tau2 rollout loop."""

    loop_cls = Tau2RolloutLoop

    def __init__(self, *args, tau2_tasks=None, **kwargs):
        # AsyncGRPOTrainer.__init__ builds the rollout worker with
        # `**self._rollout_loop_kwargs`, so the loop kwargs must be in place
        # *before* super().__init__() runs (class-level {} is the fallback).
        self._rollout_loop_kwargs = {"tasks": list(tau2_tasks or [])}
        super().__init__(*args, **kwargs)
        self._purge_stale_lora_adapters()

    def _purge_stale_lora_adapters(self):
        """The rollout vLLM outlives trainer restarts and keeps previously
        loaded trl-policy-v{N} adapters; re-loading one answers 400
        ("already been loaded") and kills training at on_train_begin."""
        client = getattr(self, "vllm_client", None)
        base = getattr(client, "server_url", None)
        if not base:
            return
        try:
            import requests
            resp = requests.get(base + "/v1/models", timeout=10)
            names = [m.get("id", "") for m in resp.json().get("data", [])]
        except Exception:
            return
        for name in names:
            if not name.startswith("trl-policy"):
                continue
            try:
                client.unload_lora_adapter(name)
                print("[tau2-trainer] unloaded stale adapter %s" % name,
                      file=sys.stderr, flush=True)
            except Exception:
                traceback.print_exc()


def load_domain_tasks():
    """All tasks of the active domain, in file order (indices are TAU2_TASKS)."""
    return load_tasks(DOMAIN)


# Kept for the airline-era callers.
load_airline_tasks = load_domain_tasks
