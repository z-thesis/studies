"""Does standardizing features change logistic regression and SVM accuracy on scikit-learn's datasets?

For four datasets that ship with scikit-learn (breast cancer, wine, iris, digits) and three classifiers with default
settings (logistic regression with max_iter 10,000, an RBF support vector machine, 5-nearest neighbours), compares
accuracy with and without StandardScaler in the pipeline over the same 50 folds (stratified 5-fold, 10 repeats).
Reports mean accuracy, the mean paired difference, and the number of folds where scaling helped or hurt.
Run from the repository's top folder: python 13-feature-scaling/run.py
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402

STUDY = "13-feature-scaling"
a = common.options(STUDY, __doc__)
started = time.time()
datasets = {"iris": load_iris} if a.quick else {"breast_cancer": load_breast_cancer, "wine": load_wine, "iris": load_iris, "digits": load_digits}
models = {"logistic_regression": lambda: LogisticRegression(max_iter=10_000), "svm_rbf": lambda: SVC(), "knn_5": lambda: KNeighborsClassifier()}
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=1 if a.quick else 10, random_state=13)
rows = []
for dname, load in datasets.items():
    X, y = load(return_X_y=True)
    spread = X.std(axis=0)
    for mname, make in models.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            raw = cross_val_score(make(), X, y, cv=cv, n_jobs=1)
            raw_warnings = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        scaled = cross_val_score(make_pipeline(StandardScaler(), make()), X, y, cv=cv, n_jobs=1)
        diff = scaled - raw
        rows.append({"dataset": dname, "model": mname, "folds": len(diff), "accuracy_raw": round(float(raw.mean()), 4),
                     "accuracy_scaled": round(float(scaled.mean()), 4), "difference_points": round(float(diff.mean()) * 100, 2),
                     "difference_sd_points": round(float(diff.std(ddof=1)) * 100, 2), "folds_scaling_better": int((diff > 0).sum()),
                     "folds_scaling_worse": int((diff < 0).sum()), "convergence_warnings_raw": raw_warnings,
                     "feature_sd_max_over_min": round(float(spread.max() / spread[spread > 0].min()), 1)})
common.save(a.out, STUDY, started, {"cv": "RepeatedStratifiedKFold(5 splits, 10 repeats, random_state=13)", "rows": rows}, a.quick,
            modules=("numpy", "sklearn"))
