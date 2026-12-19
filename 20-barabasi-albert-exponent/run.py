"""Does the Barabasi-Albert network model give a degree exponent near 3?

Grows five Barabasi-Albert networks of 100,000 nodes with m = 3 links per new node (networkx, seeds 1 to 5) and fits
a discrete power law P(k) ~ k^-alpha to each degree sequence by maximum likelihood (exact discrete likelihood with
the Hurwitz zeta function), choosing the lower cutoff k_min from 3 to 60 by the smallest Kolmogorov-Smirnov distance,
as Clauset, Shalizi and Newman (2009) describe. Theory predicts alpha = 3.
Run from the repository's top folder: python 20-barabasi-albert-exponent/run.py
"""
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import zeta

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402

STUDY = "20-barabasi-albert-exponent"
a = common.options(STUDY, __doc__)
started = time.time()
nodes = 3_000 if a.quick else 100_000
seeds = [1] if a.quick else [1, 2, 3, 4, 5]


def fit(k_all: np.ndarray, kmin: int):
    k = k_all[k_all >= kmin]
    logsum = np.log(k).sum()
    nll = lambda alpha: alpha * logsum + len(k) * np.log(zeta(alpha, kmin))  # noqa: E731
    alpha = minimize_scalar(nll, bounds=(1.5, 6.0), method="bounded", options={"xatol": 1e-8}).x
    ks = np.arange(kmin, k.max() + 1)
    model_cdf = 1 - zeta(alpha, ks + 1) / zeta(alpha, kmin)          # P(K <= k)
    emp_cdf = np.searchsorted(np.sort(k), ks, side="right") / len(k)
    return float(alpha), float(np.max(np.abs(emp_cdf - model_cdf))), int(len(k))


rows = []
for s in seeds:
    deg = np.array([d for _, d in nx.barabasi_albert_graph(nodes, 3, seed=s).degree()])
    best = None
    for kmin in range(3, 61):
        alpha, D, ntail = fit(deg, kmin)
        if ntail >= 100 and (best is None or D < best[1]):
            best = (alpha, D, ntail, kmin)
    alpha3, D3, n3 = fit(deg, 3)
    rows.append({"seed": s, "alpha": round(best[0], 4), "k_min": best[3], "tail_nodes": best[2], "ks_distance": round(best[1], 5),
                 "alpha_at_k_min_3": round(alpha3, 4), "max_degree": int(deg.max()), "mean_degree": round(float(deg.mean()), 4)})
alphas = [r["alpha"] for r in rows]
summary = {"alpha_mean": round(float(np.mean(alphas)), 4), "alpha_min": min(alphas), "alpha_max": max(alphas),
           "alpha_sd": round(float(np.std(alphas, ddof=1)), 4) if len(alphas) > 1 else None}
common.save(a.out, STUDY, started, {"nodes": nodes, "m": 3, "rows": rows, "summary": summary}, a.quick,
            modules=("numpy", "scipy", "networkx"))
