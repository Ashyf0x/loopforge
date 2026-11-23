"""Fix the train/test split of the 50 airline tasks, once, before training.

Stratification source: the pre-GRPO baseline run of the same served Qwen3-8B
through the Agentcore runtime on all 50 tau2-airline tasks
(`agentcore-full-v3-tau2-airline`, 34 pass / 16 fail).  We stratify on that
pass/fail so the test set keeps a mix of "already solved" (regression check)
and "currently failing" (headroom) tasks, then shuffle inside each stratum
with a fixed seed so the split is reproducible and not cherry-picked on
anything measured after training.

Excluded outright: tasks 1 and 16, which the earlier baseline runs showed to
be environment-doomed (they consume the whole step budget regardless of the
policy), so neither trains nor measures anything.

Usage (prints the env lines the other scripts consume):
    python split_tasks.py            # summary + export lines
    python split_tasks.py --json     # machine-readable split only
"""
import json
import random
import sys

SEED = 1337

# Baseline (agentcore-full-v3-tau2-airline, temp default, max_steps=100):
# score 0 on these, 1.0 on the rest of 0..49.
BASELINE_FAILED = [2, 3, 5, 7, 9, 14, 23, 27, 29, 32, 33, 35, 37, 38, 39, 44]
ALL_TASKS = list(range(50))
EXCLUDE = {1, 16}

N_TRAIN_FAILED = 10   # of 16 failed tasks left after exclusion
N_TEST_FAILED = 6
# the remaining (baseline-passing) tasks are split 20 train / 12 test


def build_split():
    failed = [t for t in BASELINE_FAILED if t not in EXCLUDE]
    passed = [t for t in ALL_TASKS if t not in BASELINE_FAILED and t not in EXCLUDE]

    rng = random.Random(SEED)
    rng.shuffle(failed)
    rng.shuffle(passed)

    test_failed, train_failed = failed[:N_TEST_FAILED], failed[N_TEST_FAILED:]
    test_passed, train_passed = passed[:12], passed[12:]
    assert len(train_failed) == N_TRAIN_FAILED, len(train_failed)

    train = sorted(train_failed + train_passed)
    test = sorted(test_failed + test_passed)
    assert not set(train) & set(test)
    assert len(train) + len(test) + len(EXCLUDE) == len(ALL_TASKS)
    return {"seed": SEED, "exclude": sorted(EXCLUDE),
            "train": train, "test": test,
            "baseline_failed": BASELINE_FAILED}


def main():
    split = build_split()
    if "--json" in sys.argv:
        print(json.dumps(split))
        return
    print("seed=%d excluded=%s" % (split["seed"], split["exclude"]))
    print("train (%d, %d hard): %s"
          % (len(split["train"]),
             sum(1 for t in split["train"] if t in BASELINE_FAILED),
             " ".join(map(str, split["train"]))))
    print("test  (%d, %d hard): %s"
          % (len(split["test"]),
             sum(1 for t in split["test"] if t in BASELINE_FAILED),
             " ".join(map(str, split["test"]))))
    print()
    print('export TAU2_TRAIN_TASKS="%s"' % " ".join(map(str, split["train"])))
    print('export TAU2_TEST_TASKS="%s"' % " ".join(map(str, split["test"])))


if __name__ == "__main__":
    main()
