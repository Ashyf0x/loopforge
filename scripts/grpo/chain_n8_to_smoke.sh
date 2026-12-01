#!/usr/bin/env bash
# Wait for the n=8 sampling to finish, then bring up the GRPO smoke:
# stop port-8000 vLLM -> rollout vLLM on GPU1 -> dry-run -> smoke training.
# Runs detached on 208; follow with:
#   tail -f "$GRPO_OUT_ROOT"/chain-*.log
set -u

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

mkdir -p "$GRPO_OUT_ROOT"
LOG="$GRPO_OUT_ROOT/chain-$(date +%m%d-%H%M).log"
exec >>"$LOG" 2>&1
echo "=== chain start $(date) ==="

# 1. wait for the n=8 driver to exit (max 4h)
for i in $(seq 1 240); do
  pgrep -f "[r]un-n8-solo.sh" >/dev/null || break
  sleep 60
done
if pgrep -f "[r]un-n8-solo.sh" >/dev/null; then
  echo "n8 still running after 4h; aborting chain"; exit 1
fi
echo "n8 finished $(date)"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

# 2. stop the port-8000 serving vLLM to free GPU0 for the trainer
pkill -f "[v]llm serve" 2>/dev/null || true
pkill -f "[v]llm.entrypoints.openai.api_server" 2>/dev/null || true
sleep 20
echo "after stopping :8000 vLLM:"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

# 3. start the rollout vLLM on GPU1
nohup bash "$GRPO_SCRIPTS_DIR/start_rollout_vllm.sh" >>"$GRPO_OUT_ROOT/rollout-vllm.log" 2>&1 &
RV=$!
echo "rollout vllm pid=$RV $(date)"

# 4. wait for health (max 15 min)
ok=0
for i in $(seq 1 90); do
  if curl -sf http://127.0.0.1:8010/v1/models >/dev/null 2>&1; then ok=1; break; fi
  kill -0 "$RV" 2>/dev/null || break
  sleep 10
done
if [ "$ok" != "1" ]; then
  echo "rollout vllm FAILED to become healthy $(date); tail of log:"
  tail -30 "$GRPO_OUT_ROOT/rollout-vllm.log"
  exit 1
fi
echo "rollout vllm healthy $(date)"

# 5. dry-run the orchestration path against :8010 (now uncontended)
cd "$GRPO_OUT_ROOT"
TAU2_DATA_DIR="$TAU2_DATA_DIR" \
OPENAI_BASE_URL="$OPENAI_BASE_URL" \
OPENAI_API_BASE="$OPENAI_API_BASE" \
OPENAI_API_KEY="$OPENAI_API_KEY" \
timeout 1800 "$GRPO_PY" "$GRPO_SCRIPTS_DIR/dry_run_orchestrator.py"
rc=$?
echo "dry run rc=$rc $(date)"
if [ $rc -ne 0 ]; then
  echo "dry run failed; smoke NOT started"
  exit 1
fi

# 6. launch the overfit smoke (nohups the trainer itself)
bash "$GRPO_SCRIPTS_DIR/run_smoke.sh"
echo "=== chain done $(date) ==="
