"""Where does the 2D Ising model change phase on small lattices, against Onsager's 2.269?

Simulates the ferromagnetic Ising model on L x L square lattices with periodic edges (L = 8, 16, 32; J = k_B = 1) with
the Swendsen-Wang cluster algorithm, at 11 temperatures from 2.15 to 2.40. Each point: 3 independent chains, 300
sweeps to settle, then 2,000 measured sweeps. Computes the Binder cumulant U = 1 - <m^4> / (3 <m^2>^2) and finds where
the curves of two sizes cross, an estimate of the critical temperature, which is compared with Onsager's exact value
2 / ln(1 + sqrt 2). The spread of crossings over the 3 chains gives the uncertainty.
Run from the repository's top folder: python 18-ising-critical-temperature/run.py
"""
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402

STUDY = "18-ising-critical-temperature"
ONSAGER = 2 / math.log(1 + math.sqrt(2))


def chain(job):
    L, T, seed, settle, measure = job
    g = np.random.default_rng([18, L, int(round(T * 1000)), seed])
    n = L * L
    idx = np.arange(n).reshape(L, L)
    right, down = np.roll(idx, -1, axis=1).ravel(), np.roll(idx, -1, axis=0).ravel()
    src = np.concatenate([idx.ravel(), idx.ravel()])
    dst = np.concatenate([right, down])
    p_bond = 1 - math.exp(-2 / T)
    s = g.choice(np.array([-1, 1], dtype=np.int8), n)
    m2 = m4 = 0.0
    for sweep in range(settle + measure):
        keep = (s[src] == s[dst]) & (g.random(src.size) < p_bond)
        graph = coo_matrix((np.ones(keep.sum(), dtype=np.int8), (src[keep], dst[keep])), shape=(n, n))
        k, label = connected_components(graph, directed=False)
        s = g.choice(np.array([-1, 1], dtype=np.int8), k)[label]
        if sweep >= settle:
            m = abs(float(s.sum())) / n
            m2 += m * m
            m4 += m ** 4
    m2 /= measure
    m4 /= measure
    return L, T, seed, 1 - m4 / (3 * m2 * m2), m2


def crossing(Ts, u_small, u_large):
    diff = np.array(u_large) - np.array(u_small)         # below Tc the larger lattice has the larger U
    for i in range(len(Ts) - 1):
        if diff[i] >= 0 > diff[i + 1] or diff[i] > 0 >= diff[i + 1]:
            t = diff[i] / (diff[i] - diff[i + 1])
            return Ts[i] + t * (Ts[i + 1] - Ts[i])
    return None


if __name__ == "__main__":
    a = common.options(STUDY, __doc__)
    started = time.time()
    sizes = [8, 16] if a.quick else [8, 16, 32]
    Ts = [round(x, 3) for x in (np.linspace(2.15, 2.40, 3) if a.quick else np.linspace(2.15, 2.40, 11))]
    chains = 2 if a.quick else 3
    settle, measure = (20, 100) if a.quick else (300, 2_000)
    jobs = [(L, T, c, settle, measure) for L in sizes for T in Ts for c in range(chains)]
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        out = list(pool.map(chain, jobs))
    U = {(L, T, c): u for L, T, c, u, _ in out}
    table = [{"L": L, "T": T, "binder_mean": round(float(np.mean([U[(L, T, c)] for c in range(chains)])), 5),
              "binder_sd_chains": round(float(np.std([U[(L, T, c)] for c in range(chains)], ddof=1)), 5)} for L in sizes for T in Ts]
    pairs = []
    for small, large in zip(sizes, sizes[1:]):
        per_chain = [crossing(Ts, [U[(small, T, c)] for T in Ts], [U[(large, T, c)] for T in Ts]) for c in range(chains)]
        mean_curve = crossing(Ts, [np.mean([U[(small, T, c)] for c in range(chains)]) for T in Ts],
                              [np.mean([U[(large, T, c)] for c in range(chains)]) for T in Ts])
        found = [x for x in per_chain if x is not None]
        pairs.append({"sizes": [small, large], "crossing_mean_curves": None if mean_curve is None else round(mean_curve, 4),
                      "crossing_per_chain": [None if x is None else round(x, 4) for x in per_chain],
                      "crossing_sd_chains": round(float(np.std(found, ddof=1)), 4) if len(found) > 1 else None,
                      "relative_error_vs_onsager": None if mean_curve is None else round((mean_curve - ONSAGER) / ONSAGER, 5)})
    common.save(a.out, STUDY, started, {"onsager": round(ONSAGER, 6), "temperatures": Ts, "chains": chains, "settle_sweeps": settle,
                                        "measured_sweeps": measure, "binder": table, "crossings": pairs}, a.quick,
                modules=("numpy", "scipy"))
