#!/usr/bin/env bash
# v2 - Wait for two GPUs with enough free memory, bring up the rollout vLLM
# (:8010) on one, dry-run it, then launch the 20-step GRPO smoke trainer on the
# other. Retries until it works. Only kills OUR stale vLLM; neighbours untouched.
set -u

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

mkdir -p "$GRPO_OUT_ROOT"
LOG="$GRPO_OUT_ROOT/wait2-$(date +%m%d-%H%M).log"
exec >>"$LOG" 2>&1

log() { echo "[$(date +%H:%M:%S)] $*"; }
log "=== wait v2 start (pid $$) ==="
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader

VLLM_MIB=20300     # what the rollout server needs (bf16 8B + 16k KV at util .88)
TRAIN_MIB=20000    # what the bf16 GRPO trainer needs
MAX_ATTEMPTS=60

health() { curl -sf -m 5 http://127.0.0.1:8010/health >/dev/null 2>&1; }

gpu_free() {  # -> "idx free" lines, highest free first
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
    | tr -d ' ' | awk -F, '{print $1, $2}' | sort -k2 -rn
}

vllm_gpu() {
  local pid
  pid=$(pgrep -f "[v]llm.entrypoints.openai.api_server" | head -1)
  [ -z "$pid" ] && { echo ""; return; }
  tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null \
    | awk -F= '$1=="CUDA_VISIBLE_DEVICES"{print $2}' | head -1
}

attempt=0
while [ $attempt -lt $MAX_ATTEMPTS ]; do
  attempt=$((attempt+1))
  log "--- attempt $attempt ---"

  if ! health; then
    if pgrep -f "[v]llm.entrypoints.openai.api_server" >/dev/null; then
      log "vLLM process alive but not healthy yet; waiting"
    else
      read -r RGPU RFREE < <(gpu_free | head -1)
      log "top free: $(gpu_free | head -3 | tr '\n' ' ')"
      if [ "${RFREE:-0}" -lt "$VLLM_MIB" ]; then
        log "no card with >= ${VLLM_MIB}MiB free; sleeping 120s"
        sleep 120
        continue
      fi
      pkill -f "[v]llm.entrypoints.openai.api_server" >/dev/null 2>&1
      sleep 3
      UTIL=$(awk -v f="$RFREE" 'BEGIN{u=(f-900)/24564; if(u>0.88)u=0.88; printf "%.2f",u}')
      VLOG="$GRPO_OUT_ROOT/rollout-vllm-$(date +%m%d-%H%M).log"
      log "launching rollout vLLM: gpu=$RGPU util=$UTIL log=$VLOG"
      GPU=$RGPU UTIL=$UTIL MAX_MODEL_LEN=16384 MAX_NUM_SEQS=8 \
        setsid nohup bash "$GRPO_SCRIPTS_DIR/start_rollout_vllm.sh" >"$VLOG" 2>&1 </dev/null &
    fi
    for i in $(seq 1 40); do
      sleep 8
      health && break
      if ! pgrep -f "[v]llm.entrypoints.openai.api_server" >/dev/null; then
        log "vLLM died during startup; tail:"; tail -n 12 "$VLOG" 2>/dev/null
        break
      fi
    done
    if ! health; then
      log "rollout vLLM not up; sleeping 60s"
      sleep 60
      continue
    fi
  fi
  log "rollout vLLM healthy"

  RGPU=$(vllm_gpu)
  read -r TGPU TFREE < <(gpu_free | awk -v r="$RGPU" '$1!=r' | head -1)
  log "rollout gpu=${RGPU:-?} train gpu=${TGPU:-?} free=${TFREE:-0}MiB"
  if [ "${TFREE:-0}" -lt "$TRAIN_MIB" ]; then
    log "no free card for the trainer (need ${TRAIN_MIB}MiB); sleeping 120s, keeping vLLM"
    sleep 120
    continue
  fi

  DLOG="$GRPO_OUT_ROOT/dryrun-$(date +%m%d-%H%M).log"
  log "dry-run -> $DLOG"
  export TAU2_DATA_DIR="$TAU2_DATA_DIR"
  export OPENAI_BASE_URL=http://127.0.0.1:8010/v1
  export OPENAI_API_BASE=http://127.0.0.1:8010/v1
  export OPENAI_API_KEY=no-key
  timeout 900 "$GRPO_PY" \
    "$GRPO_SCRIPTS_DIR/dry_run_orchestrator.py" 8010 >"$DLOG" 2>&1
  rc=$?
  if [ "$rc" != 0 ]; then
    log "dry-run failed rc=$rc; tail:"; tail -n 15 "$DLOG"
    sleep 120
    continue
  fi
  log "DRY RUN OK"

  log "launching smoke: train_gpu=$TGPU (rollout gpu=$RGPU)"
  TRAIN_GPU=$TGPU setsid nohup bash "$GRPO_SCRIPTS_DIR/run_smoke.sh" \
    > "$GRPO_OUT_ROOT/smoke-launch-$(date +%m%d-%H%M).log" 2>&1 </dev/null &
  sleep 20
  if pgrep -f "[t]rain_tau2_grpo" >/dev/null; then
    log "=== SMOKE LAUNCHED (trainer on gpu $TGPU) ==="
    exit 0
  fi
  log "smoke launcher exited without a trainer; retrying in 120s"
  sleep 120
done
log "=== wait v2 gave up ==="
exit 1
