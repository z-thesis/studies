"""How accurate is the normal approximation to the binomial when np is at least 5?

For every n on a log grid from 5 to 2,000 (60 values) and p from 0.005 to 0.5 in steps of 0.005, computes the largest
gap over all k between the exact binomial CDF P(X <= k) and the normal approximation with mean np and variance
np(1-p), with and without the continuity correction. Then asks how large the gap gets when the textbook rule
np >= 5 and n(1-p) >= 5 holds, and when the stricter np(1-p) >= 10 holds. Exact computation, no randomness.
Run from the repository's top folder: python 19-binomial-normal-approximation/run.py
"""
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402

STUDY = "19-binomial-normal-approximation"
a = common.options(STUDY, __doc__)
started = time.time()
ns = sorted({int(round(x)) for x in np.logspace(np.log10(5), np.log10(2000), 12 if a.quick else 60)})
ps = np.round(np.arange(0.05 if a.quick else 0.005, 0.5001, 0.05 if a.quick else 0.005), 4)
cases = []
for n in ns:
    k = np.arange(n + 1)
    for p in ps:
        mu, sd = n * p, np.sqrt(n * p * (1 - p))
        exact = stats.binom.cdf(k, n, p)
        with_cc = np.max(np.abs(exact - stats.norm.cdf((k + 0.5 - mu) / sd)))
        without = np.max(np.abs(exact - stats.norm.cdf((k - mu) / sd)))
        cases.append({"n": n, "p": float(p), "np": round(n * p, 4), "npq": round(n * p * (1 - p), 4),
                      "max_gap_cc": float(with_cc), "max_gap_no_cc": float(without)})


def worst(rows, key):
    w = max(rows, key=lambda r: r[key])
    return {"n": w["n"], "p": w["p"], "np": w["np"], "gap": round(w[key], 5)}


rule5 = [c for c in cases if c["n"] * c["p"] >= 5 and c["n"] * (1 - c["p"]) >= 5]
rule10 = [c for c in cases if c["npq"] >= 10]
summary = {"cases": len(cases), "cases_rule_np5": len(rule5), "cases_rule_npq10": len(rule10),
           "worst_rule_np5_with_cc": worst(rule5, "max_gap_cc"), "worst_rule_np5_without_cc": worst(rule5, "max_gap_no_cc"),
           "worst_rule_npq10_with_cc": worst(rule10, "max_gap_cc"), "worst_rule_npq10_without_cc": worst(rule10, "max_gap_no_cc"),
           "share_rule_np5_gap_cc_over_0.02": round(sum(c["max_gap_cc"] > 0.02 for c in rule5) / len(rule5), 4),
           "share_rule_np5_gap_cc_over_0.05": round(sum(c["max_gap_cc"] > 0.05 for c in rule5) / len(rule5), 4)}
common.save(a.out, STUDY, started, {"n_values": ns, "p_step": 0.005, "summary": summary,
                                    "examples": [c for c in cases if c["n"] in (10, 20, 50, 100, 500) and c["p"] in (0.01, 0.05, 0.1, 0.25, 0.5)]},
            a.quick, modules=("numpy", "scipy"))
