"""How much does 5-fold cross-validated accuracy vary between random splits?

Runs 5-fold cross-validation 200 times, each with a different shuffling seed, for a scaled logistic regression on
iris, wine and breast cancer (accuracy) and a scaled ridge regression on diabetes (R^2), all datasets that ship with
scikit-learn. Reports how much the mean CV score moves between seeds (SD, min, max), next to the standard error that a
single CV run would suggest (SD across its 5 folds divided by sqrt(5)).
Run from the repository's top folder: python 15-cv-split-variance/run.py
"""
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402

STUDY = "15-cv-split-variance"
a = common.options(STUDY, __doc__)
started = time.time()
seeds = 5 if a.quick else 200
tasks = {"iris": (load_iris, True)} if a.quick else {"iris": (load_iris, True), "wine": (load_wine, True),
                                                     "breast_cancer": (load_breast_cancer, True), "diabetes": (load_diabetes, False)}
rows = []
for name, (load, classify) in tasks.items():
    X, y = load(return_X_y=True)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=10_000) if classify else Ridge())
    means, single_se = [], []
    for s in range(seeds):
        cv = (StratifiedKFold if classify else KFold)(n_splits=5, shuffle=True, random_state=s)
        f = cross_val_score(model, X, y, cv=cv, scoring="accuracy" if classify else "r2")
        means.append(f.mean())
        single_se.append(f.std(ddof=1) / np.sqrt(5))
    m = np.array(means)
    rows.append({"dataset": name, "metric": "accuracy" if classify else "r2", "samples": int(X.shape[0]), "seeds": seeds,
                 "mean_of_means": round(float(m.mean()), 4), "sd_between_seeds": round(float(m.std(ddof=1)), 4),
                 "min": round(float(m.min()), 4), "max": round(float(m.max()), 4), "range_points": round(float(m.max() - m.min()) * 100, 2),
                 "typical_single_run_se": round(float(np.median(single_se)), 4)})
common.save(a.out, STUDY, started, {"seeds": "0 to 199 for the fold shuffling", "rows": rows}, a.quick, modules=("numpy", "sklearn"))
