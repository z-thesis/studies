"""Shared by every study: command-line options, the machine the run used, timing, and the results file."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def options(study: str, doc: str) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=(doc or "").strip().splitlines()[0])
    p.add_argument("--quick", action="store_true", help="tiny sizes, only to check that the script runs")
    p.add_argument("--out", default=str(ROOT / "results" / f"{study}.json"), help="where the results file goes")
    return p.parse_args()


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            return next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), platform.processor())
    except OSError:
        return platform.processor() or "unknown"


def environment(*modules: str) -> dict:
    env = {"python": platform.python_version(), "implementation": platform.python_implementation(),
           "system": platform.system(), "machine": platform.machine(), "cpu": cpu_model(), "cpu_count": os.cpu_count()}
    for name in modules:
        env[name] = getattr(importlib.import_module(name), "__version__", "?")
    return env


def median_seconds(fn, repeat: int) -> float:
    """Median wall time of fn() over `repeat` calls."""
    times = []
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times)


def save(out: str, study: str, started: float, results: dict, quick: bool, modules: tuple = ()) -> None:
    payload = {"study": study, "quick": quick, "seconds": round(time.time() - started, 2),
               "environment": environment(*modules), "results": results}
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {path}")
