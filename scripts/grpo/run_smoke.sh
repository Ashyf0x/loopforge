#!/usr/bin/env bash
# Launch the GRPO overfit-smoke on 208: TRL trainer on GPU0, rollouts via the
# rollout vLLM on GPU1 (port 8010).
# Prereqs: start_rollout_vllm.sh running; GPU0 free (n=8 sampling done).
set -euo pipefail

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

mkdir -p "$GRPO_OUT_ROOT"
cd "$GRPO_OUT_ROOT"
PY="$GRPO_PY"

# --- rollout / user-sim (litellm) env ---
export TAU2_DATA_DIR="${TAU2_DATA_DIR:-$TAU2_SRC/data}"
export TAU2_TASKS="${TAU2_TASKS:-9 21 33 39}"
# tau2 max_steps counts messages (policy turn + env response), not agent
# turns; the baseline runner uses 40 and anything below ~20 cannot finish.
export TAU2_MAX_STEPS="${TAU2_MAX_STEPS:-40}"
export TAU2_MAX_ROLLOUTS="${TAU2_MAX_ROLLOUTS:-8}"
export TAU2_SIM_MODEL="openai/qwen3.8-reasoner"
export OPENAI_BASE_URL="http://localhost:8010/v1"
export OPENAI_API_BASE="http://localhost:8010/v1"
export OPENAI_API_KEY="${OPENAI_API_KEY:-no-key}"

# --- training ---
export BASE_MODEL="${BASE_MODEL:-$AGENT_DIR/models/Qwen3-8B}"
# TRL wants the server ROOT (it appends /health, /server_info, /v1/...);
# litellm (the tau2 user simulator) needs the /v1 base.
export ROLLOUT_VLLM_URL="$ROLLOUT_URL"
export OUTPUT_DIR="${OUTPUT_DIR:-$GRPO_OUT_ROOT/smoke-$(date +%m%d-%H%M)}"
export NUM_GEN=4 MAX_COMPLETION_LENGTH=2048
# Tree-packed tokens per micro-batch: 16384 (TRL's default = max_model_len)
# OOMs -- 36 checkpointed layers each hold a [16384, 4096] bf16 input.
export TOKEN_BUDGET="${TOKEN_BUDGET:-8192}"
export BATCH=1 GRAD_ACCUM=4 MAX_STEPS=20
export LORA_RANK=32 LORA_ALPHA=64 LR=1e-5
export CUDA_VISIBLE_DEVICES="${TRAIN_GPU:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if ! curl -sf http://localhost:8010/v1/models >/dev/null; then
  echo "rollout vLLM not up on :8010 (run start_rollout_vllm.sh first)" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"
nohup "$PY" "$GRPO_SCRIPTS_DIR/train_tau2_grpo.py" >"$OUTPUT_DIR/train.log" 2>&1 &
echo "smoke training started -> $OUTPUT_DIR/train.log (pid $!)"
