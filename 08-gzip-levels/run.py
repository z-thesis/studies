"""How much smaller does gzip level 9 make text than level 6, and at what time cost?

Compresses one text corpus with zlib (the DEFLATE method that gzip uses) at levels 1 to 9. The corpus is every .py
file of the running Python's standard library (outside site-packages), in sorted path order, cut at 30 MB; its size,
file count and SHA-256 are recorded; paths that are not readable regular files (such as broken links) are skipped and listed. Reports compressed size, compression and decompression speed (median of 3).
Run from the repository's top folder: python 08-gzip-levels/run.py
"""
import hashlib
import sys
import sysconfig
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402

STUDY = "08-gzip-levels"
a = common.options(STUDY, __doc__)
started = time.time()
cap = 1_000_000 if a.quick else 30_000_000
repeat = 1 if a.quick else 3
stdlib = Path(sysconfig.get_paths()["stdlib"])
files = sorted(p for p in stdlib.rglob("*.py") if "site-packages" not in p.parts and "dist-packages" not in p.parts)
chunks, used, skipped = [], 0, []
for p in files:
    if used >= cap:
        break
    try:
        if not p.is_file():                  # a broken link or something that is not a regular file
            raise OSError("not a regular file")
        b = p.read_bytes()
    except OSError:
        skipped.append(str(p.relative_to(stdlib)))
        continue
    chunks.append(b)
    used += len(b)
data = b"".join(chunks)[:cap]
rows = []
for level in range(1, 10):
    packed = zlib.compress(data, level)
    assert zlib.decompress(packed) == data
    c = common.median_seconds(lambda: zlib.compress(data, level), repeat)
    d = common.median_seconds(lambda: zlib.decompress(packed), repeat)
    rows.append({"level": level, "compressed_bytes": len(packed), "ratio": round(len(data) / len(packed), 4),
                 "compress_mb_per_s": round(len(data) / c / 1e6, 2), "decompress_mb_per_s": round(len(data) / d / 1e6, 2),
                 "compress_seconds": round(c, 4)})
by = {r["level"]: r for r in rows}
compare = {"size_saving_9_vs_6_percent": round((1 - by[9]["compressed_bytes"] / by[6]["compressed_bytes"]) * 100, 3),
           "time_9_over_6": round(by[9]["compress_seconds"] / by[6]["compress_seconds"], 2),
           "size_saving_6_vs_1_percent": round((1 - by[6]["compressed_bytes"] / by[1]["compressed_bytes"]) * 100, 3),
           "time_6_over_1": round(by[6]["compress_seconds"] / by[1]["compress_seconds"], 2)}
corpus = {"bytes": len(data), "files_read": len(chunks), "skipped_unreadable": skipped, "sha256": hashlib.sha256(data).hexdigest(),
          "zlib_version": zlib.ZLIB_RUNTIME_VERSION}
common.save(a.out, STUDY, started, {"corpus": corpus, "repeat": repeat, "levels": rows, "compare": compare}, a.quick)
