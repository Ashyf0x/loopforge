#!/usr/bin/env bash
# Eval the rejection-sampling SFT adapter on 208:
#   1. retail holdout 8 tasks x n=3   (base: 12/24 = 50%)
#   2. airline all 50 tasks x n=3     (base: 17/149 = 11.4%)
# Loads the SFT LoRA into the rollout vLLM as sft-rs-1, unloads after.
set -u

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

mkdir -p "$GRPO_OUT_ROOT"
cd "$GRPO_OUT_ROOT"
PY="$GRPO_PY"
ADAPTER="${1:?usage: run_sft_evals.sh $SFT_OUTPUT_DIR/checkpoint-XX}"
NAME=sft-rs-1
mkdir -p eval

curl -s -X POST http://localhost:8010/v1/unload_lora_adapter \
  -H "Content-Type: application/json" -d "{\"lora_name\":\"$NAME\"}" >/dev/null 2>&1
curl -s -X POST http://localhost:8010/v1/load_lora_adapter \
  -H "Content-Type: application/json" -d "{\"lora_name\":\"$NAME\",\"lora_path\":\"$ADAPTER\"}"
echo
echo "=== adapter loaded: $NAME from $ADAPTER ==="

run_probe() {  # domain, tag, tasks ("all" = every task in the domain)
  local dom=$1 tag=$2 tasks=$3
  if [ "$tasks" = "all" ]; then
    local n=$("$PY" -c "import os,sys; sys.path.insert(0,'$GRPO_SCRIPTS_DIR'); os.environ.setdefault('TAU2_DOMAIN','$dom'); os.environ.setdefault('TAU2_DATA_DIR','$TAU2_DATA_DIR'); from tau2.run import load_tasks; print(len(load_tasks('$dom')))")
    tasks=$(seq 0 $((n - 1)))
  fi
  local ts=$(date +%m%d-%H%M)
  local log="eval/$tag-$ts.log"
  TAU2_DOMAIN=$dom TAU2_DATA_DIR="$TAU2_DATA_DIR" \
  TAU2_PROBE_TASKS="$tasks" TAU2_POLICY_MODEL=$NAME \
  TAU2_PROBE_TEMP=0.8 TAU2_PROBE_TRIALS=3 TAU2_PROBE_CONC=8 \
  TAU2_MAX_STEPS=40 TAU2_MAX_PROMPT_TOKENS=8000 \
  TAU2_SIM_MODEL=openai/qwen3.8-reasoner \
  OPENAI_BASE_URL=http://localhost:8010/v1 OPENAI_API_BASE=http://localhost:8010/v1 \
  OPENAI_API_KEY=no-key \
  "$PY" "$GRPO_SCRIPTS_DIR/probe_rewards.py" > "$log" 2>&1
  echo "=== $tag done: $log ==="
  sed -n '/=== summary/,/^$/p' "$log" | grep -E "^task" | head -n 80
}

run_probe retail "retail-holdout-sftrs" "0 18 50 75 2 31 65 102"
run_probe airline "airline-all-sftrs" "all"

curl -s -X POST http://localhost:8010/v1/unload_lora_adapter \
  -H "Content-Type: application/json" -d "{\"lora_name\":\"$NAME\"}"
echo
echo "=== all evals complete ==="
