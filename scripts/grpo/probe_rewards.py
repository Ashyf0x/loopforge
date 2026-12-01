"""Measure the reward distribution the GRPO trainer would see, before training.

Drives the SAME path as Tau2RolloutLoop.generate_one (GRPOLLMAgent +
Orchestrator + evaluate_simulation) but samples policy turns with a plain
/v1/completions POST instead of TRL, so we can pick smoke tasks that actually
have within-group reward variance at the sampling temperature.

Run in the grpo env on 208:
    OPENAI_BASE_URL=http://localhost:8010/v1 OPENAI_API_BASE=... OPENAI_API_KEY=no-key
    TAU2_PROBE_TASKS="3 4 5 6" TAU2_PROBE_TRIALS=4 TAU2_MAX_STEPS=40
    python probe_rewards.py

TAU2_DATA_DIR and BASE_MODEL default to the paths in paths.py (which mirrors
env.sh); export them only to point at a different checkout on another host.
"""
import asyncio
import json
import os
import statistics
import sys
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import requests  # noqa: E402
from trl.trainer.async_grpo_trainer import TurnRecord  # noqa: E402

from paths import BASE_MODEL as DEFAULT_BASE_MODEL  # noqa: E402
from tau2_bridge import (  # noqa: E402
    ACT_REWARD_WEIGHT,
    DOMAIN,
    FORMAT_REWARD_WEIGHT,
    GRPOLLMAgent,
    NL_REWARD_WEIGHT,
    EvaluationType,
    Tau2RolloutLoop,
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
TASK_IDX = [int(x) for x in os.environ.get("TAU2_PROBE_TASKS", "3 4 5 6").split()]
TRIALS = int(os.environ.get("TAU2_PROBE_TRIALS", "4"))
CONC = int(os.environ.get("TAU2_PROBE_CONC", "8"))
# Which policy the rollout vLLM should sample from: the base model or one of
# the LoRA adapters the trainer pushed during a run (trl-policy-v{N}).
POLICY_MODEL = os.environ.get("TAU2_POLICY_MODEL", "qwen3.8-reasoner")


class Cfg:
    vllm_server_timeout = 600


class ProbeLoop:
    """Sampling-only stand-in for AsyncRolloutLoop."""

    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        self.config = Cfg()
        self.chat_template_kwargs = {"enable_thinking": False}

    async def generate_one_turn(self, prompt_ids):
        return await asyncio.to_thread(self._post, prompt_ids)

    def _post(self, prompt_ids):
        payload = {
            "model": POLICY_MODEL,
            "prompt": list(prompt_ids),
            "max_tokens": MAX_TOKENS,
            "temperature": TEMP,
            "top_p": 1.0,
            "stop": ["<|im_end|>"],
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
    seed = zlib.crc32(("tau2-%s-%d" % (DOMAIN, index)).encode()) % (2 ** 32)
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
        print("[probe] task %d eval failed: %r" % (index, exc), flush=True)
    fmt = 1.0 if agent.format_errors == 0 else 0.0
    reward = db + ACT_REWARD_WEIGHT * act + NL_REWARD_WEIGHT * nl + FORMAT_REWARD_WEIGHT * fmt
    print("[probe] task=%d trial=%d reward=%.3f db=%.2f act=%.2f nl=%.2f fmt=%d "
          "turns=%d tool_calls=%d msgs=%d stop=%s"
          % (index, trial, reward, db, act, nl, int(fmt), len(agent.turns),
             agent.tool_call_count, len(sim.messages),
             getattr(sim, "termination_reason", "?")), flush=True)
    return {"task": index, "trial": trial, "reward": reward, "db": db,
            "act": act, "nl": nl, "fmt": fmt}


def main():
    print("[probe] url=%s temp=%s max_steps=%d tasks=%s trials=%d conc=%d model=%s"
          % (URL, TEMP, MAX_STEPS, TASK_IDX, TRIALS, CONC, POLICY_MODEL), flush=True)
    loop = ProbeLoop()
    tasks = load_tasks(DOMAIN)
    print("[probe] %d tasks available, MODEL=%s" % (len(tasks), BASE_MODEL), flush=True)

    eloop = asyncio.new_event_loop()
    threading.Thread(target=eloop.run_forever, daemon=True).start()

    jobs = [(i, t) for i in TASK_IDX for t in range(TRIALS)]
    with ThreadPoolExecutor(max_workers=CONC) as pool:
        futs = [pool.submit(run_episode, loop, tasks, i, t, eloop) for i, t in jobs]
        rows = []
        for f in futs:
            try:
                rows.append(f.result())
            except Exception as exc:
                print("[probe] episode crashed: %r" % (exc,), flush=True)

    print("\n[probe] === summary (reward = db + %.2f*act + %.2f*nl + %.2f*fmt) ==="
          % (ACT_REWARD_WEIGHT, NL_REWARD_WEIGHT, FORMAT_REWARD_WEIGHT), flush=True)
    for i in TASK_IDX:
        mine = [r for r in rows if r["task"] == i]
        if not mine:
            print("task %-3d  no episodes" % i, flush=True)
            continue
        rew = [r["reward"] for r in mine]
        npass = sum(1 for r in mine if r["db"] >= 0.99)
        sd = statistics.pstdev(rew) if len(rew) > 1 else 0.0
        print("task %-3d n=%d pass=%d/%d mean=%.3f sd=%.3f spread=%.3f "
              "act_mean=%.2f nl_mean=%.2f"
              % (i, len(mine), npass, len(mine), statistics.mean(rew), sd,
                 max(rew) - min(rew),
                 statistics.mean([r["act"] for r in mine]),
                 statistics.mean([r["nl"] for r in mine])), flush=True)


if __name__ == "__main__":
    main()
