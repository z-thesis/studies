"""Do seven riffle shuffles make a 52-card deck close to random?

Uses the Gilbert-Shannon-Reeds model of a riffle shuffle. Computes, with exact integer arithmetic, the total
variation distance between the deck's order after k shuffles (k = 1 to 12) and a uniformly random order, from the
Bayer-Diaconis formula: a permutation with r rising sequences has probability C(2^k + n - r, n) / 2^(nk), and
Eulerian numbers count the permutations with r rising sequences. As a check of the formula, it also simulates 50,000
decks shuffled seven times and compares the observed numbers of rising sequences with the exact distribution.
Run from the repository's top folder: python 11-riffle-shuffles/run.py
"""
import math
import random
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402

STUDY = "11-riffle-shuffles"
a = common.options(STUDY, __doc__)
started = time.time()
N = 52
decks = 500 if a.quick else 50_000


def eulerian(n: int) -> list:
    """row[r] = number of permutations of n with r rising sequences (r = 1..n); row[0] = 0."""
    row = [0, 1]                      # n = 1
    for m in range(2, n + 1):
        new = [0] * (m + 1)
        for r in range(1, m + 1):
            new[r] = r * (row[r] if r < len(row) else 0) + (m - r + 1) * (row[r - 1] if r - 1 < len(row) else 0)
        row = new
    return row


A = eulerian(N)
assert sum(A) == math.factorial(N)


def prob_r(k: int) -> list:
    """Exact probability, after k shuffles, that the deck shows r rising sequences (index r)."""
    total = 2 ** (N * k)
    return [Fraction(A[r] * math.comb(2 ** k + N - r, N), total) if 2 ** k + N - r >= N else Fraction(0) for r in range(N + 1)]


def tv(k: int) -> float:
    total = 2 ** (N * k)
    uni = Fraction(1, math.factorial(N))
    s = Fraction(0)
    for r in range(1, N + 1):
        p_perm = Fraction(math.comb(2 ** k + N - r, N), total) if 2 ** k + N - r >= N else Fraction(0)
        s += A[r] * abs(p_perm - uni)
    return float(s / 2)


distances = [{"shuffles": k, "total_variation": round(tv(k), 6)} for k in range(1, 13)]


def riffle(deck: list, rng: random.Random) -> list:
    cut = sum(rng.random() < 0.5 for _ in range(len(deck)))   # binomial cut
    left, right = deck[:cut], deck[cut:]
    out, i, j = [], 0, 0
    while i < len(left) or j < len(right):
        a_left, a_right = len(left) - i, len(right) - j
        if rng.random() * (a_left + a_right) < a_left:
            out.append(left[i]); i += 1
        else:
            out.append(right[j]); j += 1
    return out


def rising_sequences(deck: list) -> int:
    pos = [0] * len(deck)
    for idx, card in enumerate(deck):
        pos[card] = idx
    return 1 + sum(pos[c + 1] < pos[c] for c in range(len(deck) - 1))


rng = random.Random(11)
counts = [0] * (N + 1)
for _ in range(decks):
    d = list(range(N))
    for _ in range(7):
        d = riffle(d, rng)
    counts[rising_sequences(d)] += 1
exact7 = [float(p) for p in prob_r(7)]
observed = [c / decks for c in counts]
tv_r = 0.5 * sum(abs(o - e) for o, e in zip(observed, exact7))
mean_obs = sum(r * c for r, c in enumerate(counts)) / decks
mean_exact = sum(r * p for r, p in enumerate(exact7))
check = {"decks": decks, "shuffles": 7, "seed": 11, "mean_rising_observed": round(mean_obs, 4), "mean_rising_exact": round(mean_exact, 4),
         "tv_observed_vs_exact_rising_distribution": round(tv_r, 5)}
first_below = {str(t): next((d["shuffles"] for d in distances if d["total_variation"] < t), None) for t in (0.5, 0.25, 0.1, 0.05)}
common.save(a.out, STUDY, started, {"cards": N, "distances": distances, "first_k_below": first_below, "simulation_check": check}, a.quick)
