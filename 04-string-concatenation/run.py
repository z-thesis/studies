"""Is building a string with += slower than "".join() in CPython?

Builds one string from n pieces of 10 characters (n = 1,000 to 1,000,000) in five ways: += on a local variable,
"".join() of a ready list, a list built with append and then joined, io.StringIO, and += on a list element, where
CPython's in-place optimisation cannot apply (only up to 30,000 pieces, as it grows with the square of n).
Reports milliseconds, median of 7 runs.
Run from the repository's top folder: python 04-string-concatenation/run.py
"""
import io
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402

STUDY = "04-string-concatenation"
a = common.options(STUDY, __doc__)
started = time.time()


def plus_local(pieces):
    s = ""
    for p in pieces:
        s += p
    return s


def join_ready(pieces):
    return "".join(pieces)


def append_then_join(pieces):
    parts = []
    for p in pieces:
        parts.append(p)
    return "".join(parts)


def string_io(pieces):
    buf = io.StringIO()
    for p in pieces:
        buf.write(p)
    return buf.getvalue()


def plus_list_element(pieces):
    holder = [""]
    for p in pieces:
        holder[0] += p
    return holder[0]


methods = {"plus_local": plus_local, "join_ready": join_ready, "append_then_join": append_then_join,
           "string_io": string_io, "plus_list_element": plus_list_element}
sizes = [1_000, 10_000] if a.quick else [1_000, 10_000, 30_000, 100_000, 1_000_000]
repeat = 3 if a.quick else 7
rows = []
for n in sizes:
    pieces = [f"{i:010d}" for i in range(n)]
    expected = join_ready(pieces)
    row = {"n": n}
    for name, fn in methods.items():
        if name == "plus_list_element" and n > 30_000:
            continue
        assert fn(pieces) == expected
        row[f"{name}_ms"] = round(common.median_seconds(lambda: fn(pieces), repeat) * 1000, 4)
    row["plus_local_over_join_ready"] = round(row["plus_local_ms"] / row["join_ready_ms"], 2)
    row["plus_local_over_append_then_join"] = round(row["plus_local_ms"] / row["append_then_join_ms"], 3)
    rows.append(row)
common.save(a.out, STUDY, started, {"repeat": repeat, "piece_length": 10, "rows": rows}, a.quick)
