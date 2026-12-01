#!/usr/bin/env bash
# Rollout vLLM for TRL AsyncGRPO: base Qwen3-8B + LoRA sync, GPU0, port 8010.
# Mirrors the existing port-8000 serving server (same served name, hermes
# tool parser). The frozen tau2 user simulator also calls this server via
# litellm (OPENAI_BASE_URL=http://localhost:8010/v1 in the training env).
# GPU1 belongs to the RSI-NAS neighbour -- never point this at it.
set -euo pipefail

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

MODEL="${MODEL:-$AGENT_DIR/models/Qwen3-8B}"
PORT="${PORT:-8010}"
GPU="${GPU:-0}"
UTIL="${UTIL:-0.84}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
MAX_LORA_RANK="${MAX_LORA_RANK:-32}"
# TRL's max_staleness=3 needs max_staleness+2 = 5 live adapter versions.
MAX_LORAS="${MAX_LORAS:-6}"

# Same virtualenv as the port-8000 serving server.
source "$VLLM_ENV/bin/activate"

export CUDA_VISIBLE_DEVICES="$GPU"
export OPENAI_DISABLE_TELEMETRY=1
# System nvcc is CUDA 12.1 (no --compress-mode); flashinfer's JIT sampling
# kernel fails to compile. Use vLLM's native sampler instead.
export VLLM_USE_FLASHINFER_SAMPLER=0
# TRL's AsyncGRPO requires the dev endpoints (/version, /server_info, /pause,
# /v1/load_lora_adapter) for the LoRA weight sync.
export VLLM_SERVER_DEV_MODE=1
# /v1/load_lora_adapter + /v1/unload_lora_adapter are gated behind this env var.
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=1

# telecom's tau2 user simulator carries user-side tools and litellm sends
# tool_choice="auto"; vLLM answers that with a 400 unless auto tool choice is
# explicitly enabled. Airline/retail user sims are toolless, so they work
# without it -- telecom was the only domain that crashed.
exec python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name qwen3.8-reasoner \
  --host 127.0.0.1 \
  --port "$PORT" \
  --tensor-parallel-size 1 \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$UTIL" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --dtype bfloat16 \
  --enable-lora \
  --max-lora-rank "$MAX_LORA_RANK" \
  --max-loras "$MAX_LORAS" \
  --tool-call-parser hermes \
  --enable-auto-tool-choice
