"""Summarize a finished GRPO run from its train.log.

    python summarize_run.py /root/dh/tau2-grpo/train-1123-1456

Prints: run length, step-metric trajectory in bins, per-task rollout stats,
and a first-half / second-half comparison per task (the cheapest read on
whether the policy actually moved).
"""
import ast
import collections
import os
import re
import statistics
import sys

STEP_RE = re.compile(r"^\{\s*'loss'")
ROLL_RE = re.compile(
    r"\[tau2-loop\] task (\d+) reward=([\d.]+) db=([\d.]+) act=([\d.]+) "
    r"nl=([\d.]+) fmt=(\d) turns=(\d+) tool_calls=(\d+) ids=(\d+)"
)


def bins(rows, key, n=6):
    if not rows:
        return []
    out, size = [], max(1, len(rows) // n)
    for i in range(0, len(rows), size):
        chunk = [r[key] for r in rows[i:i + size] if key in r]
        if chunk:
            out.append((i + 1, i + len(chunk), statistics.mean(chunk)))
    return out


def main(d):
    log = os.path.join(d, "train.log")
    steps, rollouts, failed = [], [], 0
    for line in open(log, errors="replace"):
        if STEP_RE.match(line):
            try:
                raw = ast.literal_eval(line.strip())
            except Exception:
                continue
            row = {}
            for k, v in raw.items():
                try:
                    row[k] = float(v)
                except (TypeError, ValueError):
                    pass
            steps.append(row)
        elif "[tau2-loop] task" in line:
            m = ROLL_RE.search(line)
            if m:
                rollouts.append(dict(
                    task=int(m.group(1)), reward=float(m.group(2)),
                    db=float(m.group(3)), act=float(m.group(4)),
                    nl=float(m.group(5)), fmt=int(m.group(6)),
                    turns=int(m.group(7)), tool_calls=int(m.group(8)),
                    ids=int(m.group(9))))
            elif "failed" in line.lower():
                failed += 1

    print("== %s" % d)
    print("steps=%d  rollouts=%d  failed=%d" % (len(steps), len(rollouts), failed))
    runtime = None
    for line in open(log, errors="replace"):
        m = re.search(r"'train_runtime':\s*'?([\d.]+)", line)
        if m:
            runtime = float(m.group(1))
    if runtime:
        print("train_runtime=%.0f s (%.2f h)  -> %.1f s/step"
              % (runtime, runtime / 3600, runtime / max(1, len(steps))))

    for key in ("loss", "grad_norm", "reward_trained", "reward_group_std",
                "batch/samples_per_row", "sample/trained_tokens_mean",
                "batch/masked_token_frac", "rollout/queue_size",
                "sample/staleness_mean", "sample/dropped_stale_count"):
        b = bins(steps, key)
        if b:
            print("  %-32s %s" % (key, "  ".join("%.3f" % v for _, _, v in b)))

    print("\nper-task rollouts:")
    by = collections.defaultdict(list)
    for r in rollouts:
        by[r["task"]].append(r)
    half = len(rollouts) // 2
    first = collections.Counter(r["task"] for r in rollouts[:half])
    fpass = collections.Counter(r["task"] for r in rollouts[:half] if r["db"] >= 0.99)
    lpass = collections.Counter(r["task"] for r in rollouts[half:] if r["db"] >= 0.99)
    lfirst = collections.Counter(r["task"] for r in rollouts[half:])
    print("  %-5s %-4s %-9s %-7s %-10s %s" %
          ("task", "n", "mean", "pass", "p1/n1", "p2/n2"))
    for t in sorted(by):
        v = by[t]
        rew = [x["reward"] for x in v]
        p = sum(1 for x in v if x["db"] >= 0.99)
        print("  %-5d %-4d %-9.3f %-7s %-10s %s"
              % (t, len(v), statistics.mean(rew), "%d/%d" % (p, len(v)),
                 "%d/%d" % (fpass[t], first[t]), "%d/%d" % (lpass[t], lfirst[t])))
    tot = sum(1 for x in rollouts if x["db"] >= 0.99)
    print("  TOTAL pass %d/%d (%.1f%%)  mean=%.3f"
          % (tot, len(rollouts), 100.0 * tot / max(1, len(rollouts)),
             statistics.mean([x["reward"] for x in rollouts]) if rollouts else 0))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
