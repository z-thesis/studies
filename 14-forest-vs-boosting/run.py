"""Random forest or gradient boosting: which wins on scikit-learn's built-in datasets?

Compares a random forest (500 trees) with histogram gradient boosting, both otherwise at default settings, on the five
datasets that ship with scikit-learn: breast cancer, wine, iris and digits (accuracy) and diabetes (R^2). Both models
see the same 25 folds (5-fold, 5 repeats). A linear model (logistic regression or ridge, after StandardScaler) runs as
a reference. Reports mean scores, the mean paired difference and how many folds each model won.
Run from the repository's top folder: python 14-forest-vs-boosting/run.py
"""
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris, load_wine
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, RepeatedKFold, RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402

STUDY = "14-forest-vs-boosting"
a = common.options(STUDY, __doc__)
started = time.time()
trees = 50 if a.quick else 500
repeats = 1 if a.quick else 5
tasks = {"iris": (load_iris, "classification")} if a.quick else {
    "breast_cancer": (load_breast_cancer, "classification"), "wine": (load_wine, "classification"),
    "iris": (load_iris, "classification"), "digits": (load_digits, "classification"), "diabetes": (load_diabetes, "regression")}
rows = []
for name, (load, kind) in tasks.items():
    X, y = load(return_X_y=True)
    if kind == "classification":
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=14)
        models = {"random_forest": RandomForestClassifier(n_estimators=trees, random_state=0, n_jobs=-1),
                  "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=0),
                  "linear": make_pipeline(StandardScaler(), LogisticRegression(max_iter=10_000))}
        metric = "accuracy"
    else:
        cv = RepeatedKFold(n_splits=5, n_repeats=repeats, random_state=14)
        models = {"random_forest": RandomForestRegressor(n_estimators=trees, random_state=0, n_jobs=-1),
                  "hist_gradient_boosting": HistGradientBoostingRegressor(random_state=0),
                  "linear": make_pipeline(StandardScaler(), Ridge())}
        metric = "r2"
    scores = {m: cross_val_score(est, X, y, cv=cv, scoring=metric) for m, est in models.items()}
    d = scores["random_forest"] - scores["hist_gradient_boosting"]
    rows.append({"dataset": name, "metric": metric, "folds": len(d), "samples": int(X.shape[0]), "features": int(X.shape[1]),
                 "mean": {m: round(float(s.mean()), 4) for m, s in scores.items()},
                 "forest_minus_boosting_points": round(float(d.mean()) * 100, 2),
                 "difference_sd_points": round(float(d.std(ddof=1)) * 100, 2),
                 "folds_forest_better": int((d > 0).sum()), "folds_boosting_better": int((d < 0).sum()), "folds_tied": int((d == 0).sum())})
common.save(a.out, STUDY, started, {"trees": trees, "cv_repeats": repeats, "rows": rows}, a.quick, modules=("numpy", "sklearn"))
