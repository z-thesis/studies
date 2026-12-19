"""How much does checking a t-test after every 10 subjects inflate false positives?

Simulates 20,000 two-group experiments where both groups come from the same normal distribution, so every
"significant" result is a false positive. A two-sample t-test (equal variances) at alpha 0.05 is checked as subjects
arrive, and the experiment stops at the first p < 0.05. Schedules: one test at 100 per group; a test after every
10 per group up to 100; a test after every 5 per group from 10 to 100. Reports the share of experiments that ever
reached p < 0.05, with a 95% Wilson interval.
Run from the repository's top folder: python 10-optional-stopping/run.py
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402

STUDY = "10-optional-stopping"
a = common.options(STUDY, __doc__)
started = time.time()
sims = 500 if a.quick else 20_000
max_n = 100
schedules = {"once_at_100": [100], "every_10": list(range(10, 101, 10)), "every_5_from_10": list(range(10, 101, 5))}
g = np.random.default_rng(10)
a_grp = g.standard_normal((sims, max_n))
b_grp = g.standard_normal((sims, max_n))


def p_values(n: int) -> np.ndarray:
    x, y = a_grp[:, :n], b_grp[:, :n]
    sp2 = (x.var(axis=1, ddof=1) + y.var(axis=1, ddof=1)) / 2
    t = (x.mean(axis=1) - y.mean(axis=1)) / np.sqrt(sp2 * 2 / n)
    return 2 * stats.t.sf(np.abs(t), 2 * n - 2)


def wilson(k: int, n: int) -> list:
    p, z = k / n, 1.959964
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(centre - half, 5), round(centre + half, 5)]


pv = {n: p_values(n) for n in sorted({n for s in schedules.values() for n in s})}
assert np.allclose(pv[30][:50], stats.ttest_ind(a_grp[:50, :30], b_grp[:50, :30], axis=1).pvalue)  # same as SciPy's test
rows = []
for name, looks in schedules.items():
    ever = np.zeros(sims, dtype=bool)
    for n in looks:
        ever |= pv[n] < 0.05
    k = int(ever.sum())
    rows.append({"schedule": name, "looks": len(looks), "false_positive_rate": round(k / sims, 5), "wilson_95": wilson(k, sims)})
common.save(a.out, STUDY, started, {"sims": sims, "alpha": 0.05, "seed": 10, "rows": rows}, a.quick, modules=("numpy", "scipy"))
