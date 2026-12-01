"""Dry-run the bridge orchestration path without a GPU.

Stands in for the TRL rollout loop (fake tokenizer / generate_one_turn
returning a short canned completion) so the REAL tau2 env, user simulator
and db_check scoring path can be exercised end to end. The user simulator
litellm calls go to the live serving vLLM on port 8000, so OPENAI_BASE_URL
and OPENAI_API_BASE must point there.

Run in the grpo env on 208, one env line each:
    OPENAI_BASE_URL=http://localhost:8000/v1
    OPENAI_API_BASE=http://localhost:8000/v1
    OPENAI_API_KEY=no-key
    python dry_run_orchestrator.py

TAU2_DATA_DIR and BASE_MODEL default to the paths in paths.py (which mirrors
env.sh); export them only to point at a different checkout on another host.
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from trl.trainer.async_grpo_trainer import TurnRecord  # noqa: E402

from paths import BASE_MODEL as DEFAULT_BASE_MODEL  # noqa: E402
from tau2_bridge import (  # noqa: E402
    DOMAIN,
    FORMAT_REWARD_WEIGHT,
    GRPOLLMAgent,
    Rollout,
    EvaluationType,
    Tau2RolloutLoop,
    _history_to_completion,
    evaluate_simulation,
)
from tau2.domains.airline.environment import get_environment  # noqa: E402
from tau2.orchestrator.orchestrator import Orchestrator  # noqa: E402
from tau2.run import load_tasks  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

TASK_INDEX = 9  # borderline task from the GRPO pool
BASE_MODEL = DEFAULT_BASE_MODEL
CANNED_TEXT = "I can help with that. Could you please confirm the reservation ID?"


class FakeConfig:
    vllm_server_timeout = 600
    num_generations = 4
    chat_template_kwargs = {"enable_thinking": False}


class FakeLoop:
    """Minimal stand-in for AsyncRolloutLoop: enough surface for GRPOLLMAgent."""

    def __init__(self):
        print("loading tokenizer (no GPU) ...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        self.config = FakeConfig()
        self.chat_template_kwargs = {"enable_thinking": False}
        self.call_count = 0

    async def generate_one_turn(self, prompt_ids):
        self.call_count += 1
        ids = self.tokenizer.encode(CANNED_TEXT, add_special_tokens=False)
        print("policy turn: %d prompt tokens -> %d output tokens"
              % (len(prompt_ids), len(ids)), flush=True)
        return TurnRecord(prompt_ids=list(prompt_ids), output_ids=list(ids))


def main():
    loop = FakeLoop()

    real_loop = object.__new__(Tau2RolloutLoop)
    real_loop._tasks = []
    real_loop._max_steps = 8
    real_loop.config = loop.config
    real_loop.tokenizer = loop.tokenizer
    real_loop.chat_template_kwargs = loop.chat_template_kwargs
    real_loop.generate_one_turn = loop.generate_one_turn

    tasks = load_tasks(DOMAIN)
    task = tasks[TASK_INDEX]
    print("task id:", getattr(task, "id", None), flush=True)

    env = get_environment()
    user = real_loop._build_user(env, task)
    agent = GRPOLLMAgent(tools=env.get_tools(), domain_policy=env.get_policy(),
                         llm="grpo-policy", llm_args={}, loop=real_loop,
                         eloop=None)
    orchestrator = Orchestrator(domain=DOMAIN, agent=agent, user=user,
                                environment=env, task=task, max_steps=8,
                                max_errors=10, seed=real_loop._task_seed(TASK_INDEX),
                                solo_mode=False)
    print("running orchestrator (user sim -> port 8000 vLLM) ...", flush=True)
    eloop = asyncio.new_event_loop()
    try:
        agent._eloop = eloop
        sim = eloop.run_until_complete(asyncio.wait_for(
            asyncio.to_thread(orchestrator.run), timeout=600))
    finally:
        eloop.close()

    print("sim done: turns=%d tool_calls=%d format_errors=%d loop_calls=%d"
          % (len(agent.turns), agent.tool_call_count, agent.format_errors,
             loop.call_count), flush=True)
    try:
        ri = evaluate_simulation(simulation=sim, task=task,
                                 evaluation_type=EvaluationType.ALL,
                                 solo_mode=False, domain=DOMAIN)
        db_reward = float(ri.reward)
    except Exception as e:
        print("evaluate_simulation raised:", e, flush=True)
        db_reward = 0.0
    reward = db_reward + FORMAT_REWARD_WEIGHT * (1.0 if agent.format_errors == 0 else 0.0)
    completion_ids = [tid for t in agent.turns for tid in t.output_ids]
    r = Rollout(completion=_history_to_completion(agent),
                completion_ids=completion_ids, turns=agent.turns,
                tool_call_count=agent.tool_call_count, tool_failure_count=0,
                reward=reward)
    print("Rollout: reward=%s completion_ids=%d msgs=%d"
          % (r.reward, len(r.completion_ids), len(r.completion)), flush=True)
    print("DRY RUN OK: db_reward=%.2f total_reward=%.2f" % (db_reward, reward),
          flush=True)


if __name__ == "__main__":
    main()
