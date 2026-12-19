"""Does test error spike when random-feature regression has as many features as samples?

A teacher function y = tanh(x . beta) + noise (sd 0.1) on 20-dimensional Gaussian inputs gives 100 training and 2,000
test points. A student maps x to p random ReLU features and fits the minimum-norm least-squares solution (no
regularisation), for p from 10 to 2,000. Repeated with 50 seeds (new data and new features each time). Reports the
median and mean test error per p, and the same with a small ridge penalty (lambda = 0.01 per training point).
Run from the repository's top folder: python 16-double-descent/run.py
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402

STUDY = "16-double-descent"
a = common.options(STUDY, __doc__)
started = time.time()
d, n_train, n_test, noise = 20, 100, 2_000, 0.1
widths = [10, 50, 100, 200] if a.quick else [10, 20, 40, 60, 80, 90, 95, 100, 105, 110, 120, 140, 160, 200, 300, 500, 1000, 2000]
seeds = 3 if a.quick else 50
lam = 0.01
errs = {p: [] for p in widths}
null = []
ridge = {p: [] for p in widths}
for s in range(seeds):
    g = np.random.default_rng([16, s])
    beta = g.standard_normal(d) / np.sqrt(d)
    Xtr, Xte = g.standard_normal((n_train, d)), g.standard_normal((n_test, d))
    ytr = np.tanh(Xtr @ beta) + noise * g.standard_normal(n_train)
    yte = np.tanh(Xte @ beta)                      # error is measured against the noise-free target
    null.append(float(np.mean((yte - ytr.mean()) ** 2)))   # predicting the training mean everywhere
    W = g.standard_normal((max(widths), d)) / np.sqrt(d)
    for p in widths:
        Ftr, Fte = np.maximum(Xtr @ W[:p].T, 0), np.maximum(Xte @ W[:p].T, 0)
        coef = np.linalg.lstsq(Ftr, ytr, rcond=None)[0]          # minimum-norm solution when p > n
        errs[p].append(float(np.mean((Fte @ coef - yte) ** 2)))
        coef_r = np.linalg.solve(Ftr.T @ Ftr + lam * n_train * np.eye(p), Ftr.T @ ytr)
        ridge[p].append(float(np.mean((Fte @ coef_r - yte) ** 2)))
rows = [{"features": p, "features_over_samples": round(p / n_train, 3), "median_test_mse": round(float(np.median(errs[p])), 5),
         "mean_test_mse": round(float(np.mean(errs[p])), 5), "q90_test_mse": round(float(np.quantile(errs[p], 0.9)), 5),
         "ridge_median_test_mse": round(float(np.median(ridge[p])), 5)} for p in widths]
peak = max(rows, key=lambda r: r["median_test_mse"])
results = {"inputs": d, "train": n_train, "test": n_test, "noise_sd": noise, "seeds": seeds, "ridge_lambda_per_point": lam,
           "null_model_median_test_mse": round(float(np.median(null)), 5),
           "rows": rows, "peak_features": peak["features"], "peak_median_test_mse": peak["median_test_mse"],
           "ridge_peak_features": max(rows, key=lambda r: r["ridge_median_test_mse"])["features"]}
common.save(a.out, STUDY, started, results, a.quick, modules=("numpy",))
