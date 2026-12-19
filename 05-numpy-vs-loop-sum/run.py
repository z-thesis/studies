"""How much faster is NumPy than a Python loop at summing a million floats?

Sums 1,000,000 random float64 values in six ways: a for loop, the built-in sum() on a list, math.fsum() on a list,
numpy.sum() on an array, the built-in sum() on a NumPy array, and numpy.sum() on a list (which converts it first).
Reports milliseconds, median of 9 runs, and the speedup of numpy.sum() on an array over each.
Run from the repository's top folder: python 05-numpy-vs-loop-sum/run.py
"""
import math

import numpy as np
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402

STUDY = "05-numpy-vs-loop-sum"
a = common.options(STUDY, __doc__)
started = time.time()
n = 10_000 if a.quick else 1_000_000
repeat = 3 if a.quick else 9
rng = np.random.default_rng(5)
arr = rng.random(n)
lst = arr.tolist()


def for_loop():
    total = 0.0
    for v in lst:
        total += v
    return total


methods = {"for_loop": for_loop, "builtin_sum_list": lambda: sum(lst), "math_fsum_list": lambda: math.fsum(lst),
           "numpy_sum_array": lambda: np.sum(arr), "builtin_sum_array": lambda: sum(arr), "numpy_sum_list": lambda: np.sum(lst)}
ms = {name: common.median_seconds(fn, repeat) * 1000 for name, fn in methods.items()}
exact = math.fsum(lst)
results = {"n": n, "repeat": repeat, "seed": 5, "ms": {k: round(v, 4) for k, v in ms.items()},
           "numpy_array_speedup_over": {k: round(v / ms["numpy_sum_array"], 1) for k, v in ms.items() if k != "numpy_sum_array"},
           "abs_error_vs_fsum": {k: float(abs(fn() - exact)) for k, fn in methods.items()}}
common.save(a.out, STUDY, started, results, a.quick, modules=("numpy",))
