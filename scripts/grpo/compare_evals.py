"""Compare two probe_rewards.py logs task by task.

    python compare_evals.py eval/A-*.log eval/B-*.log

Reads the `[probe] task=...` episode lines (not just the summary) so it can
report per-task pass counts, mean reward, and a Wilson interval on the
aggregate pass rate.  Which arm wins is "B - A" (A is the baseline).
"""
import math
import re
import statistics
import sys

EP = re.compile(
    r"\[probe\] task=(\d+) trial=(\d+) reward=([\d.]+) db=([\d.]+) "
    r"act=([\d.]+) nl=([\d.]+) fmt=(\d) turns=(\d+) tool_calls=(\d+) "
    r"msgs=(\d+) stop=(\S+)"
)


def load(path):
    rows = []
    for line in open(path, errors="replace"):
        m = EP.search(line)
        if m:
            rows.append(dict(task=int(m.group(1)), reward=float(m.group(3)),
                             db=float(m.group(4)), act=float(m.group(5)),
                             turns=int(m.group(8)), calls=int(m.group(9)),
                             stop=m.group(11).split(".")[-1]))
    return rows


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def main(a_path, b_path):
    A, B = load(a_path), load(b_path)
    print("A = %s\nB = %s" % (a_path, b_path))
    ta = {}
    tb = {}
    for r in A:
        ta.setdefault(r["task"], []).append(r)
    for r in B:
        tb.setdefault(r["task"], []).append(r)

    def agg(rows):
        n = len(rows)
        k = sum(1 for r in rows if r["db"] >= 0.99)
        return n, k, statistics.mean([r["reward"] for r in rows]) if rows else 0.0

    na, ka, ma = agg(A)
    nb, kb, mb = agg(B)
    pa, loa, hia = wilson(ka, na)
    pb, lob, hib = wilson(kb, nb)
    print("\nA: %d episodes  pass %d/%d = %.1f%% [%.1f, %.1f]  mean=%.3f"
          % (na, ka, na, 100 * pa, 100 * loa, 100 * hia, ma))
    print("B: %d episodes  pass %d/%d = %.1f%% [%.1f, %.1f]  mean=%.3f"
          % (nb, kb, nb, 100 * pb, 100 * lob, 100 * hib, mb))

    print("\ntask   A pass/mean            B pass/mean            dmean   turnsA->B")
    for t in sorted(set(ta) | set(tb)):
        va, vb = ta.get(t, []), tb.get(t, [])
        ap = sum(1 for r in va if r["db"] >= 0.99)
        bp = sum(1 for r in vb if r["db"] >= 0.99)
        am = statistics.mean([r["reward"] for r in va]) if va else 0.0
        bm = statistics.mean([r["reward"] for r in vb]) if vb else 0.0
        at = statistics.mean([r["turns"] for r in va]) if va else 0.0
        bt = statistics.mean([r["turns"] for r in vb]) if vb else 0.0
        print("%-5d  %d/%-2d %.3f   %d/%-2d %.3f   %+.3f   %4.1f->%.1f"
              % (t, ap, len(va), am, bp, len(vb), bm, bm - am, at, bt))

    stops = {}
    for name, rows in (("A", A), ("B", B)):
        c = {}
        for r in rows:
            c[r["stop"]] = c.get(r["stop"], 0) + 1
        stops[name] = c
    print("\nstop reasons  A=%s  B=%s" % (stops["A"], stops["B"]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
