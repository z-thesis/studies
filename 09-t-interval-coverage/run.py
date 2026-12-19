"""Does the 95% t-interval cover the true mean 95% of the time for skewed data?

Draws 100,000 samples of size n (5 to 200) from four distributions with known means (normal, exponential,
chi-square with 1 degree of freedom, lognormal with sigma 1), builds the usual 95% Student t-interval for the mean
from each, and counts how often it contains the true mean. Reports coverage, its Monte Carlo standard error, and how
many misses fall below and above.
Run from the repository's top folder: python 09-t-interval-coverage/run.py
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402

STUDY = "09-t-interval-coverage"
a = common.options(STUDY, __doc__)
started = time.time()
reps = 2_000 if a.quick else 100_000
sizes = [5, 30] if a.quick else [5, 10, 20, 30, 50, 100, 200]
chunk = 20_000
dists = {
    "normal": (lambda g, s: g.standard_normal(s), 0.0),
    "exponential": (lambda g, s: g.exponential(1.0, s), 1.0),
    "chi_square_1": (lambda g, s: g.chisquare(1, s), 1.0),
    "lognormal_sigma_1": (lambda g, s: g.lognormal(0.0, 1.0, s), math.exp(0.5)),
}
rows = []
for di, (name, (draw, mu)) in enumerate(dists.items()):
    for n in sizes:
        g = np.random.default_rng([9, di, n])
        tq = stats.t.ppf(0.975, n - 1)
        hit = low = high = 0
        done = 0
        while done < reps:
            m = min(chunk, reps - done)
            x = draw(g, (m, n))
            mean = x.mean(axis=1)
            half = tq * x.std(axis=1, ddof=1) / math.sqrt(n)
            lo, hi = mean - half, mean + half
            hit += int(np.sum((lo <= mu) & (mu <= hi)))
            low += int(np.sum(hi < mu))      # the whole interval lies below the true mean
            high += int(np.sum(lo > mu))
            done += m
        cov = hit / reps
        rows.append({"distribution": name, "n": n, "coverage": round(cov, 5), "mc_se": round(math.sqrt(cov * (1 - cov) / reps), 5),
                     "miss_below": round(low / reps, 5), "miss_above": round(high / reps, 5)})
common.save(a.out, STUDY, started, {"reps": reps, "nominal": 0.95, "seed": "numpy default_rng([9, distribution index, n])",
                                    "rows": rows}, a.quick, modules=("numpy", "scipy"))
