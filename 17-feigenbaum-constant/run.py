"""How close does the logistic map's period doubling come to Feigenbaum's 4.669?

Finds the superstable parameters r_n of the logistic map x -> r x (1 - x), where the point x = 1/2 lies on an orbit of
period 2^n, for n = 0 to 13, by Newton's method in 60-digit arithmetic (mpmath). Each guess comes from the two before
it. Then forms the ratios delta_n = (r_(n-1) - r_(n-2)) / (r_n - r_(n-1)) and compares them with Feigenbaum's constant
4.669201609102990671853203820466 (OEIS A006890).
Run from the repository's top folder: python 17-feigenbaum-constant/run.py
"""
import sys
import time
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402

STUDY = "17-feigenbaum-constant"
a = common.options(STUDY, __doc__)
started = time.time()
mp.mp.dps = 60
FEIGENBAUM = mp.mpf("4.669201609102990671853203820466")
top = 7 if a.quick else 13
half = mp.mpf(1) / 2


def orbit(r, steps):
    """x after `steps` iterations from 1/2, and its derivative with respect to r."""
    x, dx = half, mp.mpf(0)
    for _ in range(steps):
        x, dx = r * x * (1 - x), x * (1 - x) + r * (1 - 2 * x) * dx
    return x, dx


def superstable(guess, n):
    r = guess
    for _ in range(60):
        x, dx = orbit(r, 2 ** n)
        step = (x - half) / dx
        r -= step
        if abs(step) < mp.mpf(10) ** -50:
            break
    x_half, _ = orbit(r, 2 ** (n - 1)) if n > 0 else (None, None)
    assert n == 0 or abs(x_half - half) > mp.mpf(10) ** -10, "converged to an orbit of a shorter period"
    return r


rs = [mp.mpf(2), 1 + mp.sqrt(5)]                 # n = 0 and n = 1 in closed form
for n in range(2, top + 1):
    gap = rs[-1] - rs[-2]
    ratio = (rs[-2] - rs[-3]) / gap if len(rs) > 2 else mp.mpf("4.7")
    rs.append(superstable(rs[-1] + gap / ratio, n))
rows = []
for n in range(len(rs)):
    row = {"n": n, "period": 2 ** n, "r": mp.nstr(rs[n], 20)}
    if n >= 2:
        delta = (rs[n - 1] - rs[n - 2]) / (rs[n] - rs[n - 1])
        row.update({"delta": mp.nstr(delta, 15), "abs_error": mp.nstr(abs(delta - FEIGENBAUM), 3)})
    rows.append(row)
common.save(a.out, STUDY, started, {"digits": 60, "feigenbaum_reference": mp.nstr(FEIGENBAUM, 31), "rows": rows}, a.quick, modules=("mpmath",))
