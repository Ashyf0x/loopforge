#!/usr/bin/env bash
# Rejection-sampling SFT for the tau2 retail flywheel, GPU2 only
# (GPU0=rollout vLLM, GPU1/GPU3=RSI-NAS neighbours -- never touch).
set -euo pipefail
cd /root/dh/tau2-grpo
CFG="${1:-/root/dh/tau2-grpo/sft-rs-retail.yaml}"
export CUDA_VISIBLE_DEVICES=2
export TOKENIZERS_PARALLELISM=false
/root/dh/Agent/train-env/bin/llamafactory-cli train "$CFG" 2>&1 | tee sft-rs.train.log
echo "=== sft done; last ckpts ==="
ls -1 /root/dh/sft-outputs/qwen3-8b-rs-retail | grep checkpoint | sort -V | tail -n 3
