#!/usr/bin/env bash
# Launch the real GRPO run on 208: train split only (see split_tasks.py),
# rollouts served by the rollout vLLM on GPU0 (port 8010).
#
# The test split (18 tasks) stays untouched here; evaluate before/after with
# probe_rewards.py using the same env but TAU2_PROBE_TASKS="$TAU2_TEST_TASKS"
# and TAU2_POLICY_MODEL=<adapter or qwen3.8-reasoner> at TAU2_PROBE_TEMP=0.
set -euo pipefail

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

mkdir -p "$GRPO_OUT_ROOT"
cd "$GRPO_OUT_ROOT"
PY="$GRPO_PY"

# --- which tau2 domain, and the train/test split (fixed seed, see split_tasks.py) ---
# The task indices below are AIRLINE indices. For retail/telecom set
# TAU2_DOMAIN and pass TAU2_TASKS explicitly (both have 114 tasks).
export TAU2_DOMAIN="${TAU2_DOMAIN:-airline}"
#   train: 30 tasks, 10 of them baseline-failed
#   test : 18 tasks,  6 of them baseline-failed
export TAU2_TRAIN_TASKS="0 5 6 7 8 9 11 13 14 17 19 20 21 22 23 24 25 32 33 34 35 36 39 40 41 42 43 44 46 49"
export TAU2_TEST_TASKS="2 3 4 10 12 15 18 26 27 28 29 30 31 37 38 45 47 48"
# Variance probe 2026-11-23 (eval/train-split-t08-1123-1420.log, temp 0.8,
# n=2 over the 30 train tasks): only these carry reward spread the GRPO
# advantage can use.  The other 17 sat flat at ~0.100 (format reward only),
# i.e. zero-std groups -> no gradient, pure wasted rollouts.  Task 13 is kept
# on smoke evidence (0.10 -> 0.30 across 20 steps at n=4) even though the
# 2-trial probe landed on its floor.
export TAU2_SIGNAL_TASKS="5 6 7 8 9 13 19 32 33 34 42 43 46"
export TAU2_TASKS="${TAU2_TASKS:-$TAU2_SIGNAL_TASKS}"
# The two lists above are AIRLINE indices. Handing them to retail/telecom would
# silently train on the wrong tasks, so require an explicit list for any other
# domain.
if [ "$TAU2_DOMAIN" != "airline" ] && [ -z "${TAU2_TASKS_EXPLICIT:-}" ] && [ "${TAU2_TASKS}" = "$TAU2_SIGNAL_TASKS" ]; then
  echo "TAU2_DOMAIN=$TAU2_DOMAIN needs an explicit TAU2_TASKS (airline signal list is the default)" >&2
  exit 2
fi

# --- rollout / user-sim (litellm) env ---
export TAU2_DATA_DIR="${TAU2_DATA_DIR:-$TAU2_SRC/data}"
# tau2 max_steps counts messages (policy turn + env response), not agent
# turns; the baseline runner uses 100, the smoke used 40 and most episodes
# terminate well below it.
export TAU2_MAX_STEPS="${TAU2_MAX_STEPS:-40}"
export TAU2_MAX_ROLLOUTS="${TAU2_MAX_ROLLOUTS:-8}"
export TAU2_SIM_MODEL="openai/qwen3.8-reasoner"
export OPENAI_BASE_URL="http://localhost:8010/v1"
export OPENAI_API_BASE="http://localhost:8010/v1"
export OPENAI_API_KEY="${OPENAI_API_KEY:-no-key}"

# --- training ---
export BASE_MODEL="${BASE_MODEL:-$AGENT_DIR/models/Qwen3-8B}"
export ROLLOUT_VLLM_URL="$ROLLOUT_URL"
export OUTPUT_DIR="${OUTPUT_DIR:-$GRPO_OUT_ROOT/train-$(date +%m%d-%H%M)}"
# A rollout takes ~20 policy turns of ~300 tokens over a long conversation,
# and the decode rate on a 4090 falls as the context grows. Measured at the
# first launch (train-1123-1438): ~3-4 rollouts/min, i.e. ~10 min per
# optimizer step at 4 accumulated rows. Budget below is tuned for a ~8-12h
# run: 16 rollouts/step (2 rows x 8 generations) x 120 steps.
export NUM_GEN="${NUM_GEN:-8}"
export MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-1536}"
# Prompt-token cap for a policy turn (system + first user turn + recent
# tail); the rollout server's window is max_model_len - max_tokens.
export TAU2_MAX_PROMPT_TOKENS="${TAU2_MAX_PROMPT_TOKENS:-8000}"
# Tree-packed tokens per micro-batch: 16384 (TRL's default = max_model_len)
# OOMs -- 36 checkpointed layers each hold a [16384, 4096] bf16 input.
export TOKEN_BUDGET="${TOKEN_BUDGET:-8192}"
export BATCH=1 GRAD_ACCUM="${GRAD_ACCUM:-2}"
export MAX_STEPS="${MAX_STEPS:-120}"
export SAVE_STEPS="${SAVE_STEPS:-20}"
export LORA_RANK=32 LORA_ALPHA=64 LR="${LR:-1e-5}"
export CUDA_VISIBLE_DEVICES="${TRAIN_GPU:-2}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if ! curl -sf http://localhost:8010/v1/models >/dev/null; then
  echo "rollout vLLM not up on :8010 (run start_rollout_vllm.sh first)" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"
nohup "$PY" "$GRPO_SCRIPTS_DIR/train_tau2_grpo.py" >"$OUTPUT_DIR/train.log" 2>&1 &
echo "training started -> $OUTPUT_DIR/train.log (pid $!)"
echo "train tasks: $TAU2_TASKS"
