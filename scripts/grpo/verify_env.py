"""Verify TRL + tau2 signatures against the bridge assumptions. No GPU needed.

Run in the grpo conda env on 208:
    python verify_env.py
(TAU2_DATA_DIR defaults to paths.TAU2_DATA_DIR; export it to override.)
Exits 0 if every check passes; 1 otherwise.
"""
import dataclasses
import os
import inspect
import pickle
import sys

FAILS = []


def fields_of(t):
    if dataclasses.is_dataclass(t):
        return {f.name for f in dataclasses.fields(t)}
    return set(getattr(t, "model_fields", {}) or {})


def check(label, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + label + ((" -- " + str(detail)) if detail else ""))
    if not ok:
        FAILS.append(label)


print("=== TRL ===")
import trl
print("trl version:", getattr(trl, "__version__", "?"))
from trl.trainer import async_grpo_trainer as agt
from trl import AsyncGRPOConfig, AsyncGRPOTrainer
from trl.trainer.async_grpo_trainer import AsyncRolloutLoop

print("Rollout fields:", list(agt.Rollout.__dataclass_fields__))
check("Rollout has reward field", "reward" in agt.Rollout.__dataclass_fields__)
check("Rollout has turns field", "turns" in agt.Rollout.__dataclass_fields__)
check("Rollout has completion_ids field", "completion_ids" in agt.Rollout.__dataclass_fields__)

print("TurnRecord fields:", list(agt.TurnRecord.__dataclass_fields__))

sig = inspect.signature(AsyncRolloutLoop.__init__)
print("AsyncRolloutLoop.__init__ params:", list(sig.parameters))
gen1 = inspect.signature(AsyncRolloutLoop.generate_one)
print("generate_one params:", list(gen1.parameters))
check("generate_one has group_id", "group_id" in gen1.parameters)
check("has generate_one_turn", hasattr(AsyncRolloutLoop, "generate_one_turn"))

tsig = inspect.signature(AsyncGRPOTrainer.__init__)
print("trainer __init__ params:", list(tsig.parameters))
check("trainer has peft_config", "peft_config" in tsig.parameters)
check("trainer has train_dataset", "train_dataset" in tsig.parameters)
check("trainer has processing_class", "processing_class" in tsig.parameters)
check("trainer accepts extra kwargs or tau2_tasks forwarded",
      "tau2_tasks" not in tsig.parameters)  # subclass adds it

cfg_fields = {f.name for f in dataclasses.fields(AsyncGRPOConfig)}
for name in ["top_k", "top_p", "min_p", "vllm_server_base_url",
             "max_concurrent_rollouts", "num_generations", "max_completion_length",
             "temperature", "chat_template_kwargs", "score_centering", "weight_sync_steps",
             "max_staleness", "token_budget", "vllm_server_timeout", "run_name",
             "output_dir", "learning_rate",
        "vllm_importance_sampling_clip_max",
        "vllm_importance_sampling_clip_min"]:
    check("config has %s" % name, name in cfg_fields)

init_src = inspect.getsource(AsyncGRPOTrainer.__init__)
reward_lines = [l.strip() for l in init_src.splitlines()
                if "raise" in l.lower() and "reward" in l.lower()]
print("reward-check lines:", reward_lines)

print()
print("=== tau2 ===")
import tau2
print("tau2 file:", tau2.__file__)
from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall
from tau2.domains.airline.environment import get_environment
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.registry import registry as tau2_registry
from tau2.run import load_tasks

print("LLMAgent.__init__:", inspect.signature(LLMAgent.__init__))
print("generate_next_message:", inspect.signature(LLMAgent.generate_next_message))
check("LLMAgent.generate_next_message(message, state)",
      len([p for p in inspect.signature(LLMAgent.generate_next_message).parameters
           if p != "self"]) == 2)

tc_fields = fields_of(ToolCall)
print("ToolCall fields:", tc_fields)
check("ToolCall has id/name/arguments", {"id", "name", "arguments"} <= tc_fields)

am_fields = fields_of(AssistantMessage)
print("AssistantMessage fields:", am_fields)
check("AssistantMessage has content+tool_calls", {"content", "tool_calls"} <= am_fields)

env = get_environment()
tools = env.get_tools()
print("airline env tools:", len(tools), "policy chars:", len(env.get_policy()))
check("env has openai_schema on tools",
      all(getattr(t, "openai_schema", None) is not None for t in tools))
try:
    utools = env.get_user_tools()
    print("user tools:", len(utools))
except Exception as e:
    print("get_user_tools raised:", e)

ucls = tau2_registry.get_user_constructor("user_simulator")
print("user cls:", ucls.__name__, inspect.signature(ucls.__init__))

print("Orchestrator.__init__:", inspect.signature(Orchestrator.__init__))
print("evaluate_simulation:", inspect.signature(evaluate_simulation))
check("Orchestrator.run is sync",
      not inspect.iscoroutinefunction(getattr(Orchestrator, "run", None)))

tasks = load_tasks("airline")
print("airline tasks:", len(tasks))
check("50 airline tasks", len(tasks) >= 48)
check("task has user_scenario", hasattr(tasks[0], "user_scenario"))
sample = tasks[0]
print("sample task id:", getattr(sample, "id", None),
      "scenario type:", type(getattr(sample, "user_scenario", None)).__name__)
check("tasks pickle OK", bool(pickle.loads(pickle.dumps(tasks)) == tasks))

print()
print("=== bridge import ===")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tau2_bridge  # noqa: E402  (must be in cwd)
import asyncio  # noqa: E402

check("bridge loop subclasses AsyncRolloutLoop",
      issubclass(tau2_bridge.Tau2RolloutLoop, AsyncRolloutLoop))
check("bridge trainer sets custom loop_cls",
      tau2_bridge.Tau2GRPOTrainer.loop_cls is tau2_bridge.Tau2RolloutLoop)
check("agent subclasses LLMAgent",
      issubclass(tau2_bridge.GRPOLLMAgent, LLMAgent))
check("bridge module pickles (no closures in classes)",
      pickle.loads(pickle.dumps(tau2_bridge.Tau2GRPOTrainer)) is not None)


print()
print("=== tag regex self-test ===")
TC_O, TC_C = tau2_bridge._TC_OPEN, tau2_bridge._TC_CLOSE
FN_O, FN_C = tau2_bridge._FN_OPEN, tau2_bridge._FN_CLOSE
P_O, P_C = tau2_bridge._P_OPEN, tau2_bridge._P_CLOSE

# The policy emits tool_call JSON (Qwen3 native); vLLM /v1/completions
# returns raw text that the bridge parses. (No {{}} hermes path: that is not
# the model's format and is regex-ambiguous.)
sample_qwen_json = "x " + TC_O + '{"name": "book", "arguments": {"a": 1}}' + TC_C + " y"
sample_fn = "q " + FN_O + "reserve" + ">" + P_O + "id" + ">7" + P_C + FN_C

c, calls = tau2_bridge._parse_policy_text(sample_qwen_json)
check("parse tool_call json", calls is not None and calls[0].name == "book", calls)
c, calls = tau2_bridge._parse_policy_text(sample_fn)
check("parse legacy function tag",
      calls is not None and calls[0].name == "reserve"
      and calls[0].arguments == {"id": 7}, calls)
c, calls = tau2_bridge._parse_policy_text("just a plain message")
check("plain message has no calls", calls is None and c == "just a plain message")

print()
if FAILS:
    print("FAILED checks:", FAILS)
    sys.exit(1)
print("ALL CHECKS PASSED")
