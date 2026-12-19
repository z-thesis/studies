"""How often does a random walk in three dimensions return to its start?

Simulates 100,000 simple random walks on the 3D integer lattice for 2,000 steps each and records the first return
to the origin. Reports the share that has returned by step N, estimates the share that ever returns by fitting
P(N) = P_inf - c / sqrt(N) to the last part of the curve, and compares it with Polya's return probability
1 - 1/u, where u = sqrt(6) / (32 pi^3) * Gamma(1/24) Gamma(5/24) Gamma(7/24) Gamma(11/24) (Watson's integral).
The uncertainty of the estimate comes from 200 bootstrap resamples of the walks.
Run from the repository's top folder: python 12-random-walk-3d-return/run.py
"""
import sys
import time
from pathlib import Path

import mpmath
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402

STUDY = "12-random-walk-3d-return"
a = common.options(STUDY, __doc__)
started = time.time()
walks = 2_000 if a.quick else 100_000
steps = 200 if a.quick else 2_000
batch = 2_000
g = np.random.default_rng(12)
moves = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.int16)
first = np.full(walks, -1, dtype=np.int32)       # first return step, -1 if none within `steps`
for start in range(0, walks, batch):
    m = min(batch, walks - start)
    pos = np.cumsum(moves[g.integers(0, 6, size=(m, steps))], axis=1, dtype=np.int16)   # (m, steps, 3)
    home = ~pos.any(axis=2)                                            # at the origin after step t+1
    has = home.any(axis=1)
    idx = np.where(has, home.argmax(axis=1) + 1, -1)
    first[start:start + m] = idx
checkpoints = [n for n in (10, 50, 100, 250, 500, 1000, 1500, 2000) if n <= steps]


def curve(f: np.ndarray) -> dict:
    return {n: float(np.mean((f > 0) & (f <= n))) for n in checkpoints}


def extrapolate(c: dict) -> float:
    xs = np.array([n ** -0.5 for n in checkpoints if n >= steps // 4])
    ys = np.array([c[n] for n in checkpoints if n >= steps // 4])
    slope, intercept = np.polyfit(xs, ys, 1)      # P(N) = intercept + slope / sqrt(N)
    return float(intercept)


base = curve(first)
est = extrapolate(base)
boot = []
for _ in range(200):
    s = first[g.integers(0, walks, walks)]
    boot.append(extrapolate(curve(s)))
mpmath.mp.dps = 30
u = mpmath.sqrt(6) / (32 * mpmath.pi ** 3) * mpmath.gamma(mpmath.mpf(1) / 24) * mpmath.gamma(mpmath.mpf(5) / 24) \
    * mpmath.gamma(mpmath.mpf(7) / 24) * mpmath.gamma(mpmath.mpf(11) / 24)
polya = float(1 - 1 / u)
results = {"walks": walks, "steps": steps, "seed": 12, "returned_by": {str(k): round(v, 5) for k, v in base.items()},
           "extrapolated_ever": round(est, 5), "extrapolated_bootstrap_sd": round(float(np.std(boot, ddof=1)), 5),
           "fit_points": [n for n in checkpoints if n >= steps // 4], "watson_u": float(u), "polya_exact": round(polya, 6),
           "difference": round(est - polya, 5)}
common.save(a.out, STUDY, started, results, a.quick, modules=("numpy", "mpmath"))
