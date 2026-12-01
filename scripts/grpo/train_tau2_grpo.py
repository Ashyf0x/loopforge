"""Entry point: GRPO over tau2-airline via the TRL AsyncGRPO bridge.

Runs on 208 in the `grpo` conda env. The trainer owns the HF model + LoRA on
GPU0; rollouts are served by the separate vLLM on GPU1 (port 8010) which the
trainer pushes LoRA adapters into (trl-policy-v{N}).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import AsyncGRPOConfig

from paths import BASE_MODEL as DEFAULT_BASE_MODEL
from paths import GRPO_OUT_ROOT as DEFAULT_OUTPUT_ROOT
from tau2_bridge import DOMAIN, TASK_MARKER, Tau2GRPOTrainer, load_domain_tasks

BASE_MODEL = os.environ.get("BASE_MODEL", DEFAULT_BASE_MODEL)


def _env_int(name, default):
    try:
        return int(os.environ.get(name, str(default)))
    except Exception:
        return default


def _env_float(name, default):
    try:
        return float(os.environ.get(name, str(default)))
    except Exception:
        return default


def _env_bool(name, default):
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.lower() in ("1", "true", "yes")


def build_dataset():
    tasks = load_domain_tasks()
    want = os.environ.get("TAU2_TASKS", "").split()
    idxs = [int(w) for w in want] if want else list(range(len(tasks)))
    idxs = [i for i in idxs if 0 <= i < len(tasks)]
    if not idxs:
        raise SystemExit("no valid TAU2_TASKS indices")
    rows = [
        {"prompt": [{"role": "user", "content": TASK_MARKER + str(i)}],
         "task_index": i}
        for i in idxs
    ]
    return Dataset.from_list(rows), tasks


def main():
    dataset, tasks = build_dataset()
    print("domain=%s: %d tasks available; training on indices %s"
          % (DOMAIN, len(tasks), [r["task_index"] for r in dataset]), flush=True)

    cfg_kwargs = dict(
        output_dir=os.environ.get("OUTPUT_DIR", os.path.join(DEFAULT_OUTPUT_ROOT, "smoke")),
        run_name=os.environ.get("RUN_NAME", "tau2-grpo-smoke"),
        vllm_server_base_url=os.environ.get("ROLLOUT_VLLM_URL", "http://localhost:8010"),
        num_generations=_env_int("NUM_GEN", 4),
        max_completion_length=_env_int("MAX_COMPLETION_LENGTH", 2048),
        temperature=_env_float("TEMP", 0.8),
        top_p=1.0,
        top_k=0,
        max_concurrent_rollouts=_env_int("TAU2_MAX_ROLLOUTS", 4),
        chat_template_kwargs={"enable_thinking": _env_bool("TAU2_ENABLE_THINKING", False)},
        learning_rate=_env_float("LR", 1e-5),
        per_device_train_batch_size=_env_int("BATCH", 1),
        gradient_accumulation_steps=_env_int("GRAD_ACCUM", 4),
        max_steps=_env_int("MAX_STEPS", 20),
        # Tokens per tree-packed micro-batch. TRL defaults this to the vLLM
        # max_model_len (16384), and each of the 36 checkpointed layers keeps
        # its [N, hidden] input: 36 * 16384 * 4096 * 2B = 4.8GB, which OOMs a
        # 24GB card during the backward recompute on top of the 16GB model.
        token_budget=_env_int("TOKEN_BUDGET", 8192),
        bf16=True,
        # TRL defaults model_init_kwargs dtype to float32 (8B -> 32GB -> OOM).
        model_init_kwargs={"dtype": "bfloat16"},
        gradient_checkpointing=True,
        logging_steps=1,
        save_steps=_env_int("SAVE_STEPS", 50),
        report_to="none",
        seed=1337,
    )
    args = AsyncGRPOConfig(**cfg_kwargs)

    peft = LoraConfig(
        r=_env_int("LORA_RANK", 32),
        lora_alpha=_env_int("LORA_ALPHA", 64),
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )

    trainer = Tau2GRPOTrainer(
        model=BASE_MODEL,
        args=args,
        train_dataset=dataset,
        processing_class=AutoTokenizer.from_pretrained(BASE_MODEL),
        peft_config=peft,
        tau2_tasks=tasks,
    )
    trainer.train()


if __name__ == "__main__":
    main()
