"""How large is float32 summation error over 10 million numbers: loop, NumPy, math.fsum?

Sums n uniform random float32 values in [0, 1) (n = 100,000, 1,000,000 and 10,000,000) in several ways and compares
each sum with the exact sum of the same values (math.fsum on their float64 copies, which is correctly rounded):
plain left-to-right float32 addition (numpy.cumsum in float32), numpy.sum in float32 (pairwise), numpy.sum with a
float64 accumulator, and Kahan's compensated sum in float32 (up to 1,000,000 values, as it runs as a Python loop).
Run from the repository's top folder: python 06-float32-summation-error/run.py
"""
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402

STUDY = "06-float32-summation-error"
a = common.options(STUDY, __doc__)
started = time.time()
sizes = [1_000, 10_000] if a.quick else [100_000, 1_000_000, 10_000_000]
rng = np.random.default_rng(6)


def kahan32(x):
    s = np.float32(0.0)
    c = np.float32(0.0)
    for v in x:
        y = v - c
        t = s + y
        c = (t - s) - y
        s = t
    return s


rows = []
for n in sizes:
    x = rng.random(n, dtype=np.float32)
    exact = math.fsum(x.astype(np.float64).tolist())
    sums = {"sequential_float32": float(np.cumsum(x, dtype=np.float32)[-1]),
            "numpy_pairwise_float32": float(np.sum(x, dtype=np.float32)),
            "numpy_float64_accumulator": float(np.sum(x, dtype=np.float64))}
    if n <= 1_000_000:
        sums["kahan_float32"] = float(kahan32(x))
    rows.append({"n": n, "exact": exact, "sums": sums,
                 "relative_error": {k: abs(v - exact) / exact for k, v in sums.items()},
                 "float32_epsilon": float(np.finfo(np.float32).eps)})
common.save(a.out, STUDY, started, {"seed": 6, "distribution": "uniform [0, 1) float32", "rows": rows}, a.quick, modules=("numpy",))
