"""Does SQLite insert faster with WAL journal mode than with its defaults?

Inserts rows one at a time, each in its own transaction (autocommit), into a fresh SQLite file, under four settings:
journal_mode DELETE (the default) or WAL, each with synchronous FULL (the default) or NORMAL. For comparison it also
inserts all rows in one transaction under the defaults. Reports rows per second, median of 3 fresh databases each.
The database files go to a scratch folder beside the working directory, on the machine's own disk, whose file system
type is recorded, because sync costs depend on the disk.
Run from the repository's top folder: python 07-sqlite-wal-inserts/run.py
"""
import os
import shutil
import sqlite3
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402

STUDY = "07-sqlite-wal-inserts"
a = common.options(STUDY, __doc__)
started = time.time()
rows_per_run = 100 if a.quick else 5_000
runs = 1 if a.quick else 3
scratch_parent = Path(os.getcwd()) / ".scratch"
scratch_parent.mkdir(exist_ok=True)


def file_system(path: Path) -> str:
    best, kind = "", "unknown"
    try:
        with open("/proc/mounts") as f:
            for line in f:
                _, mount, fstype = line.split()[:3]
                if str(path).startswith(mount) and len(mount) > len(best):
                    best, kind = mount, fstype
    except OSError:
        pass
    return kind


def one_run(journal: str, sync: str, batch: bool) -> float:
    folder = Path(tempfile.mkdtemp(dir=scratch_parent))
    try:
        con = sqlite3.connect(folder / "t.db", isolation_level=None)
        con.execute(f"PRAGMA journal_mode={journal}")
        con.execute(f"PRAGMA synchronous={sync}")
        con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT, value REAL)")
        rows = [(f"row {i}", i * 0.5) for i in range(rows_per_run)]
        t = time.perf_counter()
        if batch:
            con.execute("BEGIN")
            con.executemany("INSERT INTO t (name, value) VALUES (?, ?)", rows)
            con.execute("COMMIT")
        else:
            for r in rows:
                con.execute("INSERT INTO t (name, value) VALUES (?, ?)", r)
        elapsed = time.perf_counter() - t
        assert con.execute("SELECT count(*) FROM t").fetchone()[0] == rows_per_run
        con.close()
        return rows_per_run / elapsed
    finally:
        shutil.rmtree(folder, ignore_errors=True)


settings = [("DELETE", "FULL", False), ("DELETE", "NORMAL", False), ("WAL", "FULL", False), ("WAL", "NORMAL", False),
            ("DELETE", "FULL", True)]
out = []
for journal, sync, batch in settings:
    rates = [one_run(journal, sync, batch) for _ in range(runs)]
    out.append({"journal_mode": journal, "synchronous": sync, "one_transaction": batch,
                "rows_per_second_median": round(statistics.median(rates), 1), "rows_per_second_runs": [round(r, 1) for r in rates]})
default = out[0]["rows_per_second_median"]
for row in out:
    row["speedup_over_default"] = round(row["rows_per_second_median"] / default, 2)
common.save(a.out, STUDY, started, {"rows_per_run": rows_per_run, "runs": runs, "sqlite_version": sqlite3.sqlite_version,
                                    "file_system": file_system(scratch_parent), "settings": out}, a.quick)
