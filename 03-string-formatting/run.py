"""Are f-strings faster than str.format() and %-formatting in Python 3.10?

Times four ways to build the same strings: an f-string, str.format(), %-formatting and concatenation with str() and
format(). Two cases: a string, a float with three decimals and an integer; and two plain values. Reports nanoseconds
per string, median of 9 runs of 200,000 each.
Run from the repository's top folder: python 03-string-formatting/run.py
"""
import timeit
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402

STUDY = "03-string-formatting"
a = common.options(STUDY, __doc__)
started = time.time()
repeat, number = (3, 1_000) if a.quick else (9, 200_000)
setup = "name = 'alpha'; x = 3.14159265; n = 42"
cases = {
    "mixed": {
        "f_string": "f'{name}: {x:.3f} ({n})'",
        "str_format": "'{}: {:.3f} ({})'.format(name, x, n)",
        "percent": "'%s: %.3f (%d)' % (name, x, n)",
        "concatenation": "name + ': ' + format(x, '.3f') + ' (' + str(n) + ')'",
    },
    "plain": {
        "f_string": "f'{name}-{n}'",
        "str_format": "'{}-{}'.format(name, n)",
        "percent": "'%s-%d' % (name, n)",
        "concatenation": "name + '-' + str(n)",
    },
}
out = {}
for case, stmts in cases.items():
    for stmt in stmts.values():   # every method builds the same text
        assert eval(stmt, {}, dict(name="alpha", x=3.14159265, n=42)) == eval(stmts["f_string"], {}, dict(name="alpha", x=3.14159265, n=42))
    row = {}
    for method, stmt in stmts.items():
        times = sorted(timeit.repeat(stmt, setup=setup, repeat=repeat, number=number))
        row[f"{method}_ns"] = round(times[repeat // 2] / number * 1e9, 2)
    base = row["f_string_ns"]
    row.update({f"{m}_over_f_string": round(row[f"{m}_ns"] / base, 3) for m in stmts if m != "f_string"})
    out[case] = row
common.save(a.out, STUDY, started, {"repeat": repeat, "number": number, "cases": out}, a.quick)
