"""From what list length does a set lookup beat a list lookup in Python?

For containers of n integers (n from 1 to 1024), times 1,000 membership tests (`q in container`), half of them for
items that are there and half for items that are not, in a list and in a set with the same items. Reports nanoseconds
per test, median of 9 runs, with and without the loop's own cost (an empty loop over the same queries).
Run from the repository's top folder: python 02-set-vs-list-lookup/run.py
"""
import random
import timeit
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402

STUDY = "02-set-vs-list-lookup"
a = common.options(STUDY, __doc__)
started = time.time()
sizes = [1, 4, 16] if a.quick else [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64, 128, 256, 1024]
repeat, number = (3, 5) if a.quick else (9, 200)
rng = random.Random(2)
rows = []
for n in sizes:
    items = list(range(n))
    rng.shuffle(items)
    queries = [rng.randrange(n) for _ in range(500)] + [n + rng.randrange(1_000_000) for _ in range(500)]
    rng.shuffle(queries)
    env = {"qs": queries, "lst": items, "st": set(items)}
    med = lambda stmt: sorted(timeit.repeat(stmt, globals=env, repeat=repeat, number=number))[repeat // 2] / number / len(queries) * 1e9  # noqa: E731
    empty = med("for q in qs: pass")
    lst, st = med("for q in qs: q in lst"), med("for q in qs: q in st")
    rows.append({"n": n, "list_ns": round(lst, 2), "set_ns": round(st, 2), "empty_loop_ns": round(empty, 2),
                 "list_net_ns": round(lst - empty, 2), "set_net_ns": round(st - empty, 2), "set_faster": st < lst})
faster_from = None
for i, r in enumerate(rows):
    if all(x["set_faster"] for x in rows[i:]):
        faster_from = r["n"]
        break
common.save(a.out, STUDY, started, {"repeat": repeat, "number": number, "queries": 1000, "seed": 2, "rows": rows,
                                    "set_faster_from_n": faster_from}, a.quick)
