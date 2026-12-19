"""Does list.sort() run faster on already sorted lists than on shuffled ones?

Times list.sort() on lists of random floats that are shuffled, already sorted, or sorted in reverse, at three sizes.
Each timing sorts a fresh copy; the median of 15 runs is reported.
Run from the repository's top folder: python 01-sort-presorted/run.py
"""
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402

STUDY = "01-sort-presorted"
a = common.options(STUDY, __doc__)
started = time.time()
sizes = [1_000] if a.quick else [10_000, 100_000, 1_000_000]
repeats = 3 if a.quick else 15
rng = random.Random(1)
rows = []
for n in sizes:
    data = [rng.random() for _ in range(n)]
    cases = {"shuffled": data, "sorted": sorted(data), "reversed": sorted(data, reverse=True)}
    row = {"n": n}
    for name, base in cases.items():
        times = []
        for _ in range(repeats):
            copy = list(base)
            t = time.perf_counter()
            copy.sort()
            times.append(time.perf_counter() - t)
        row[f"{name}_ms_median"] = round(statistics.median(times) * 1000, 4)
        row[f"{name}_ms_min"] = round(min(times) * 1000, 4)
    row["shuffled_over_sorted"] = round(row["shuffled_ms_median"] / row["sorted_ms_median"], 2)
    row["shuffled_over_reversed"] = round(row["shuffled_ms_median"] / row["reversed_ms_median"], 2)
    rows.append(row)
common.save(a.out, STUDY, started, {"repeats": repeats, "seed": 1, "rows": rows}, a.quick)
