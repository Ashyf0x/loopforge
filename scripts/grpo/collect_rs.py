"""Collect rejection-sampling SFT data from the base policy (retail).

Runs tau2 retail episodes with the BASE Qwen3-8B (served by the rollout
vLLM) via the same path as probe_rewards.py. Every successful episode
(db=1) is stored as one JSON line: full OpenAI-format chat + tool schemas,
rendered exactly as the rollout sees it (_to_chat). rs_to_lf.py turns each
line into one LlamaFactory openai-format SFT sample.

grpo env on 208:
  TAU2_DOMAIN=retail
  OPENAI_BASE_URL=http://localhost:8010/v1 OPENAI_API_KEY=no-key
  TAU2_PROBE_TASKS="6 10 11" TAU2_PROBE_TRIALS=8
  python collect_rs.py

TAU2_DATA_DIR, BASE_MODEL and TAU2_RS_OUT default to the paths in paths.py
(which mirrors env.sh); export them only to override.
"""
import asyncio
import json
import os
import sys
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import requests  # noqa: E402
from trl.trainer.async_grpo_trainer import TurnRecord  # noqa: E402

from paths import BASE_MODEL as DEFAULT_BASE_MODEL  # noqa: E402
from paths import RS_COLLECT_DIR  # noqa: E402
from tau2_bridge import (  # noqa: E402
    ACT_REWARD_WEIGHT,
    DOMAIN,
    FORMAT_REWARD_WEIGHT,
    GRPOLLMAgent,
    NL_REWARD_WEIGHT,
    EvaluationType,
    Tau2RolloutLoop,
    _to_chat,
    evaluate_simulation,
    get_environment,
)
from tau2.orchestrator.orchestrator import Orchestrator  # noqa: E402
from tau2.run import load_tasks  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

BASE_MODEL = os.environ.get("BASE_MODEL", DEFAULT_BASE_MODEL)
URL = os.environ.get("OPENAI_BASE_URL", "http://localhost:8010/v1").rstrip("/")
TEMP = float(os.environ.get("TAU2_PROBE_TEMP", "0.8"))
MAX_TOKENS = int(os.environ.get("TAU2_PROBE_MAX_TOKENS", "2048"))
MAX_STEPS = int(os.environ.get("TAU2_MAX_STEPS", "40"))
TASK_IDX = [int(x) for x in os.environ.get("TAU2_PROBE_TASKS", "").split()]
TRIALS = int(os.environ.get("TAU2_PROBE_TRIALS", "8"))
CONC = int(os.environ.get("TAU2_PROBE_CONC", "8"))
OUT = os.environ.get("TAU2_RS_OUT", os.path.join(RS_COLLECT_DIR, "retail.jsonl"))
_LOCK = threading.Lock()


def save(rec):
    with _LOCK, open(OUT, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()


class Cfg:
    vllm_server_timeout = 600


class ProbeLoop:
    """Sampling-only stand-in for AsyncRolloutLoop (probe_rewards.py)."""

    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        self.config = Cfg()
        self.chat_template_kwargs = {"enable_thinking": False}

    async def generate_one_turn(self, prompt_ids):
        return await asyncio.to_thread(self._post, prompt_ids)

    def _post(self, prompt_ids):
        payload = {
            "model": "qwen3.8-reasoner",
            "prompt": list(prompt_ids),
            "max_tokens": MAX_TOKENS,
            "temperature": TEMP,
            "top_p": 1.0,  # NOTE: stop tokens intentionally omitted; MAX_TOKENS bounds turns

        }
        resp = requests.post(URL + "/completions", json=payload, timeout=600)
        resp.raise_for_status()
        text = resp.json()["choices"][0]["text"]
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        return TurnRecord(prompt_ids=list(prompt_ids), output_ids=list(ids))


def run_episode(loop, tasks, index, trial, eloop):
    task = tasks[index]
    env = get_environment()
    agent = GRPOLLMAgent(tools=env.get_tools(), domain_policy=env.get_policy(),
                         llm="grpo-policy", llm_args={}, loop=loop, eloop=eloop)
    user = Tau2RolloutLoop._build_user(loop, env, task)
    # trial-specific seed: rejection sampling needs fresh user-sim paths so
    # re-runs of the same task can succeed differently (a fixed per-task seed
    # would replay the identical user on every trial).
    seed = zlib.crc32(("rs-%s-%d-%d" % (DOMAIN, index, trial)).encode()) % (2 ** 32)
    orch = Orchestrator(domain=DOMAIN, agent=agent, user=user, environment=env,
                        task=task, max_steps=MAX_STEPS, max_errors=10,
                        seed=seed, solo_mode=False)
    sim = orch.run()
    db = act = nl = 0.0
    try:
        ri = evaluate_simulation(simulation=sim, task=task,
                                 evaluation_type=EvaluationType.ALL,
                                 solo_mode=False, domain=DOMAIN)
        db = float(ri.reward)
        acts = [float(c.action_reward) for c in (ri.action_checks or [])]
        nls = [1.0 if c.met else 0.0 for c in (ri.nl_assertions or [])]
        act = sum(acts) / len(acts) if acts else 0.0
        nl = sum(nls) / len(nls) if nls else 0.0
    except Exception as exc:
        print("[rs] task %d eval failed: %r" % (index, exc), flush=True)
    fmt = 1.0 if agent.format_errors == 0 else 0.0
    reward = db + ACT_REWARD_WEIGHT * act + NL_REWARD_WEIGHT * nl + FORMAT_REWARD_WEIGHT * fmt
    print("[rs] task=%d trial=%d reward=%.3f db=%.2f act=%.2f nl=%.2f fmt=%d "
          "turns=%d stop=%s"
          % (index, trial, reward, db, act, nl, int(fmt), len(agent.turns),
             getattr(sim, "termination_reason", "?")), flush=True)
    if db >= 0.99:
        state = agent._last_state
        chat = _to_chat(list(state.system_messages) + list(state.messages))
        save({"task": index, "trial": trial, "db": db, "reward": reward,
              "act": act, "nl": nl, "turns": len(agent.turns),
              "chat": chat, "tools": agent._tool_schemas})
        print("[rs]   SAVED db=1 episode (%d assistant msgs)"
              % sum(1 for m in chat if m.get("role") == "assistant"), flush=True)
    return {"task": index, "trial": trial, "reward": reward, "db": db}


def main():
    if not TASK_IDX:
        raise SystemExit("TAU2_PROBE_TASKS is required")
    print("[rs] url=%s temp=%s max_steps=%d tasks=%s trials=%d conc=%d out=%s"
          % (URL, TEMP, MAX_STEPS, TASK_IDX, TRIALS, CONC, OUT), flush=True)
    import collections
    with _LOCK:
        os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
        open(OUT, "w").close()  # fresh run
    loop = ProbeLoop()
    tasks = load_tasks(DOMAIN)
    print("[rs] %d tasks available" % len(tasks), flush=True)
    eloop = asyncio.new_event_loop()
    threading.Thread(target=eloop.run_forever, daemon=True).start()
    jobs = [(i, t) for i in TASK_IDX for t in range(TRIALS)]
    rows = []
    with ThreadPoolExecutor(max_workers=CONC) as pool:
        futs = [pool.submit(run_episode, loop, tasks, i, t, eloop) for i, t in jobs]
        for f in futs:
            try:
                rows.append(f.result())
            except Exception as exc:
                print("[rs] episode crashed: %r" % (exc,), flush=True)
    per = collections.Counter()
    for r in rows:
        per[r["task"]] += 1 if r["db"] >= 0.99 else 0
    print("\n[rs] === saved db=1 per task ===", flush=True)
    for i in TASK_IDX:
        print("task %-4d db1=%d/%d" % (i, per.get(i, 0), TRIALS), flush=True)
    print("[rs] total episodes=%d saved=%d -> %s"
          % (len(rows), sum(per.values()), OUT), flush=True)


if __name__ == "__main__":
    main()
