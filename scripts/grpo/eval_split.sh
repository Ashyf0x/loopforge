#!/usr/bin/env bash
# Score a policy (base model or a LoRA adapter the trainer pushed) on a split
# of the airline tasks, through the SAME harness the trainer rolls out in
# (probe_rewards.py: GRPOLLMAgent + Orchestrator + evaluate_simulation).
#
#   ./eval_split.sh trl-policy-v28            # test split, temp 0
#   ./eval_split.sh qwen3.8-reasoner train    # base model on the train split
#   SPLIT=signal TAU2_PROBE_TEMP=0.8 ./eval_split.sh trl-policy-v28
#
# Adapter names are whatever the rollout vLLM exposes on /v1/models
# (curl -s http://localhost:8010/v1/models | grep -o 'trl-policy-v[0-9]*' | sort -V | tail -1).
set -euo pipefail

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

mkdir -p "$GRPO_OUT_ROOT"
cd "$GRPO_OUT_ROOT"
PY="$GRPO_PY"

MODEL="${1:-qwen3.8-reasoner}"
SPLIT="${2:-${SPLIT:-test}}"

# The named splits below are airline indices. For another domain pass `all`
# or an explicit task list (retail/telecom each have 114 tasks).
export TAU2_DOMAIN="${TAU2_DOMAIN:-airline}"
case "$TAU2_DOMAIN" in
  airline) N_TASKS=50 ;;
  retail)  N_TASKS=114 ;;
  telecom) N_TASKS=114 ;;
  mock)    N_TASKS=9 ;;
  *)       N_TASKS="${N_TASKS:-0}" ;;
esac

TEST_TASKS="2 3 4 10 12 15 18 26 27 28 29 30 31 37 38 45 47 48"
TRAIN_TASKS="0 5 6 7 8 9 11 13 14 17 19 20 21 22 23 24 25 32 33 34 35 36 39 40 41 42 43 44 46 49"
SIGNAL_TASKS="5 6 7 8 9 13 19 32 33 34 42 43 46"

case "$SPLIT" in
  test|train|signal)
    if [ "$TAU2_DOMAIN" != "airline" ]; then
      echo "split '$SPLIT' is an airline task list; pass 'all' or explicit indices" >&2
      exit 2
    fi ;;
esac

case "$SPLIT" in
  test)   TASKS="$TEST_TASKS" ;;
  train)  TASKS="$TRAIN_TASKS" ;;
  signal) TASKS="$SIGNAL_TASKS" ;;
  all)    TASKS="$(seq -s ' ' 0 $((N_TASKS - 1)))" ;;
  *)      TASKS="$SPLIT" ;;   # an explicit task list
esac

export TAU2_DATA_DIR="${TAU2_DATA_DIR:-$TAU2_SRC/data}"
export TAU2_PROBE_TASKS="$TASKS"
export TAU2_POLICY_MODEL="$MODEL"
export TAU2_PROBE_TEMP="${TAU2_PROBE_TEMP:-0}"
export TAU2_PROBE_TRIALS="${TAU2_PROBE_TRIALS:-1}"
export TAU2_PROBE_CONC="${TAU2_PROBE_CONC:-8}"
export TAU2_MAX_STEPS="${TAU2_MAX_STEPS:-40}"
export TAU2_MAX_PROMPT_TOKENS="${TAU2_MAX_PROMPT_TOKENS:-8000}"
export TAU2_SIM_MODEL="openai/qwen3.8-reasoner"
export OPENAI_BASE_URL="http://localhost:8010/v1"
export OPENAI_API_BASE="http://localhost:8010/v1"
export OPENAI_API_KEY="${OPENAI_API_KEY:-no-key}"

TAG="$(echo "$SPLIT" | tr ' ' '_')"
# An explicit long task list would make an unreadable filename.
[ "${#TAG}" -gt 40 ] && TAG="$(echo "$TAG" | md5sum | cut -c1-8)n$(echo "$TASKS" | wc -w)"
LOG="eval/${TAU2_DOMAIN}-${TAG}-${MODEL}-$(date +%m%d-%H%M).log"
mkdir -p eval
echo "domain=$TAU2_DOMAIN model=$MODEL split=$SPLIT tasks=$TASKS temp=$TAU2_PROBE_TEMP trials=$TAU2_PROBE_TRIALS -> $LOG"
setsid nohup "$PY" "$GRPO_SCRIPTS_DIR/probe_rewards.py" < /dev/null > "$LOG" 2>&1 &
echo "pid $! (tail -f $LOG)"
