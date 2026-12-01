#!/usr/bin/env bash
# Local-side watchdog for a remote eval probe on 208.
# Each poll opens a fresh SSH connection (survives drops). Exits early when the
# probe pid is gone, else after MAX_POLLS minutes, then dumps the summary block.
set -u

PID="${PID:?set PID}"
LOG="${LOG:?set LOG}"
MAX_POLLS="${MAX_POLLS:-40}"

# HostName/User/Port live in ~/.ssh/config as the "gpu208" alias.
SSH_HOST="${GRPO_SSH_HOST:-gpu208}"
SSH=(ssh -i "$HOME/.ssh/id_ed25519" -o BatchMode=yes -o IdentitiesOnly=yes
     -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=20
     "$SSH_HOST")

for i in $(seq 1 "$MAX_POLLS"); do
  out=$("${SSH[@]}" "if [ -d /proc/$PID ]; then echo ALIVE; else echo GONE; fi" 2>/dev/null)
  if [ "$out" = "GONE" ]; then
    echo "=== probe $PID finished (poll $i/$MAX_POLLS) ==="
    break
  elif [ "$out" = "ALIVE" ]; then
    sleep 60
  else
    echo "(ssh retry at poll $i)"
    sleep 20
  fi
done

echo "=== $LOG ==="
"${SSH[@]}" "sed -n '/=== summary/,/^\$/p' $LOG; echo; echo episodes:; grep -c '\[probe\] task=' $LOG; echo crashes:; grep -cE 'Traceback|CUDA out of memory' $LOG"
