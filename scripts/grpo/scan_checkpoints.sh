#!/usr/bin/env bash
# Scan every checkpoint of a training run on a held-out task list, one adapter
# at a time (max_loras=6, so load -> eval -> unload). Runs on 208 in the
# pipeline's output root (GRPO_OUT_ROOT, /root/dh/tau2-grpo by default).
# Each eval is 8 tasks x 3 trials at temp 0.8.
#
#   RUN_DIR=$GRPO_OUT_ROOT/train-retail-lr3e5-1124-0853 \
#   CKPTS="10 20 30 40 50 60 70 80 90" ./scan_checkpoints.sh
set -u

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

mkdir -p "$GRPO_OUT_ROOT"
cd "$GRPO_OUT_ROOT"
PY="$GRPO_PY"
RUN_DIR="${RUN_DIR:?set RUN_DIR}"
PREFIX="${PREFIX:-lr3}"
CKPTS="${CKPTS:-10 20 30 40 50 60 70 80 90}"
TASKS="${TASKS:-0 18 50 75 2 31 65 102}"
mkdir -p scan

for s in $CKPTS; do
  name="$PREFIX-ckpt-$s"
  echo "=== loading $name from $RUN_DIR/checkpoint-$s ==="
  curl -s -X POST http://localhost:8010/v1/load_lora_adapter \
    -H "Content-Type: application/json" \
    -d "{\"lora_name\":\"$name\",\"lora_path\":\"$RUN_DIR/checkpoint-$s\"}"
  echo
  TAU2_DOMAIN=retail \
  TAU2_DATA_DIR="$TAU2_DATA_DIR" \
  TAU2_PROBE_TASKS="$TASKS" \
  TAU2_POLICY_MODEL="$name" \
  TAU2_PROBE_TEMP=0.8 TAU2_PROBE_TRIALS=3 TAU2_PROBE_CONC=8 \
  TAU2_MAX_STEPS=40 TAU2_MAX_PROMPT_TOKENS=8000 \
  TAU2_SIM_MODEL=openai/qwen3.8-reasoner \
  OPENAI_BASE_URL=http://localhost:8010/v1 OPENAI_API_BASE=http://localhost:8010/v1 \
  OPENAI_API_KEY=no-key \
  "$PY" "$GRPO_SCRIPTS_DIR/probe_rewards.py" > "scan/$name.log" 2>&1
  echo "=== $name done ==="
  sed -n '/=== summary/,/^$/p' "scan/$name.log" | grep -E "^task"
  curl -s -X POST http://localhost:8010/v1/unload_lora_adapter \
    -H "Content-Type: application/json" -d "{\"lora_name\":\"$name\"}"
  echo
done
echo "=== scan complete ==="
