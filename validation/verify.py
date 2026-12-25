"""Verify the archived LIBERO scores using only the Python standard library.

Usage:
    python validation/verify.py [path/to/episodes.csv]
"""
import csv
import sys
from collections import Counter
from pathlib import Path

LIMITS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
EXPECTED = {
    500: (24, 37, 33, 1),
    1000: (81, 93, 66, 59),
    1500: (100, 100, 94, 90),
    2000: (100, 100, 98, 92),
    2500: (98, 99, 96, 95),
    3000: (98, 100, 96, 96),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(path):
    runs = {step: {} for step in EXPECTED}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for line, row in enumerate(csv.DictReader(f), start=2):
            step, state, success, motion = (int(row[k]) for k in
                ("step", "initial_state", "success", "motion_steps"))
            suite, task = row["suite"], row["task"]
            key = (suite, task, state)
            require(step in runs and suite in LIMITS and task.strip(), f"Invalid task at line {line}")
            require(state in range(10) and success in (0, 1), f"Invalid trial at line {line}")
            require(0 < motion <= LIMITS[suite], f"Invalid motion count at line {line}")
            require(key not in runs[step], f"Duplicate trial at line {line}")
            runs[step][key] = success

    print("Step  Spatial  Object  Goal  Long   Total   Success")
    for step, run in runs.items():
        require(len(run) == 400 and run.keys() == runs[500].keys(), f"Unmatched trials at {step}")
        counts = []
        for suite in LIMITS:
            tasks = {task for s, task, _ in run if s == suite}
            require(len(tasks) == 10, f"Wrong task count for {step} {suite}")
            counts.append(sum(v for (s, _, _), v in run.items() if s == suite))
        require(tuple(counts) == EXPECTED[step], f"Score mismatch at {step}: {counts}")
        total = sum(counts)
        print(f"{step:4} {counts[0]:8} {counts[1]:7} {counts[2]:5} {counts[3]:5} {total:7} {total/400:9.2%}")

    paired = Counter((runs[2000][k], runs[3000][k]) for k in runs[2000])
    require(paired == {(1, 1): 383, (1, 0): 7, (0, 1): 7, (0, 0): 3}, "Paired results differ")
    print("PASS | 2,400 episodes | 400 matched initial states | 14 changed outcomes")


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("episodes.csv"))
