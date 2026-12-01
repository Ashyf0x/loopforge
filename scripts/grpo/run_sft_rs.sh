#!/usr/bin/env bash
# Rejection-sampling SFT for the tau2 retail flywheel, GPU2 only
# (GPU0=rollout vLLM, GPU1/GPU3=RSI-NAS neighbours -- never touch).
set -euo pipefail

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

mkdir -p "$GRPO_OUT_ROOT" "$SFT_OUTPUT_DIR"
cd "$GRPO_OUT_ROOT"

# sft-rs-retail.yaml is a template: LLaMA-Factory does not expand environment
# variables, so substitute the paths from env.sh into a rendered copy first.
CFG_SRC="${1:-$GRPO_SCRIPTS_DIR/sft-rs-retail.yaml}"
CFG="$GRPO_OUT_ROOT/sft-rs-retail.rendered.yaml"
sed -e "s|@GRPO_MODEL@|$BASE_MODEL|g" \
    -e "s|@GRPO_DATASET_DIR@|$TRAINING_DATA_DIR/lf|g" \
    -e "s|@GRPO_SFT_OUT@|$SFT_OUTPUT_DIR|g" \
    "$CFG_SRC" >"$CFG"

export CUDA_VISIBLE_DEVICES=2
export TOKENIZERS_PARALLELISM=false
"$LLAMAFACTORY_CLI" train "$CFG" 2>&1 | tee sft-rs.train.log
echo "=== sft done; last ckpts ==="
ls -1 "$SFT_OUTPUT_DIR" | grep checkpoint | sort -V | tail -n 3
