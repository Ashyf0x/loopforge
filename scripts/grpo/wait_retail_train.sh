#!/usr/bin/env bash
# Local-side watchdog for the retail GRPO run on 208.
# Each poll opens a fresh SSH connection, so a dropped connection just retries
# instead of killing the watcher (that happened twice with a single long ssh).
# Exits early as soon as the trainer pid is gone, or after MAX_POLLS minutes.
set -u

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

RUN_DIR="${RUN_DIR:-$GRPO_OUT_ROOT/train-retail-1124-0426}"
PID="${PID:-2185461}"
LOG="${LOG:-$RUN_DIR/train.log}"
MAX_POLLS="${MAX_POLLS:-45}"

# HostName/User/Port live in ~/.ssh/config as the "gpu208" alias.
SSH_HOST="${GRPO_SSH_HOST:-gpu208}"
SSH=(ssh -i "$HOME/.ssh/id_ed25519" -o BatchMode=yes -o IdentitiesOnly=yes
     -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=20
     "$SSH_HOST")

for i in $(seq 1 "$MAX_POLLS"); do
  out=$("${SSH[@]}" "if [ -d /proc/$PID ]; then echo ALIVE; else echo GONE; fi" 2>/dev/null)
  if [ "$out" = "GONE" ]; then
    echo "=== trainer $PID exited (poll $i/$MAX_POLLS) ==="
    break
  elif [ "$out" = "ALIVE" ]; then
    sleep 60
  else
    echo "(ssh retry at poll $i)"
    sleep 20
  fi
done

echo "=== status ==="
"${SSH[@]}" "
tr '\r' '\n' < $LOG | grep -oE '[0-9]+/150 \[' | tail -n 1
echo '--- loss / entropy / reward / group_std (last 6 steps) ---'
tr '\r' '\n' < $LOG | grep 'loss' | tail -n 6 | grep -oE \"(loss|entropy|reward_trained|reward_group_std|grad_norm)': '[^']*'\"
echo '--- db=1 vs db=0 over the whole run ---'
grep -c 'db=1.00' $LOG
grep -c 'db=0.00' $LOG
echo '--- crash markers ---'
grep -cE 'Traceback|CUDA out of memory|OutOfMemoryError' $LOG
echo '--- checkpoints ---'
ls -d $RUN_DIR/checkpoint-* 2>/dev/null || echo none
echo '--- adapters loaded on vllm ---'
curl -s http://localhost:8010/v1/models | grep -oE '\"id\":\"[^\"]*\"' | tr '\n' ' '
"
