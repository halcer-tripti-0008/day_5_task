"""Task D - reproducible benchmark: loop vs vectorized summary metrics.

Method
------
* Data: ``generate_tickets(n, seed=42)`` -> ``resolution_hours`` (includes
  ~10% NaN), so both implementations do the same work, including NaN handling.
* Array creation is done *once, outside the timed region*; only the metric
  computation is timed.  The loop version receives a Python ``list`` (its
  natural input), the vectorized one a ``float64`` ndarray.
* Correctness is checked before timing: both results must agree within
  ``rtol=1e-9``; otherwise the benchmark aborts (a fast wrong answer is
  worthless).
* ``timeit.repeat(repeat=R, number=N)``; we report the **minimum** per-call
  time (least disturbed by OS noise) and the median for context.
* The speed ratio is reported as measured, for this machine only.  No claim is
  made beyond the sizes and hardware recorded in the output.

Run:  ``python -m ticket_analytics.benchmark``  (writes ``results/benchmark.md``)
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
import timeit
from pathlib import Path

import numpy as np

from .arrays import field_to_array, generate_tickets
from .metrics import STAT_KEYS, summary_metrics, summary_metrics_loop

DEFAULT_SIZES = (100, 1_000, 10_000, 100_000)


def results_match(a: dict, b: dict, rtol: float = 1e-9) -> bool:
    for key in STAT_KEYS:
        x, y = a[key], b[key]
        if isinstance(x, float) and math.isnan(x):
            if not (isinstance(y, float) and math.isnan(y)):
                return False
        elif not math.isclose(x, y, rel_tol=rtol, abs_tol=1e-12):
            return False
    return True


def time_call(func, arg, repeat: int, number: int) -> dict[str, float]:
    runs = timeit.repeat(lambda: func(arg), repeat=repeat, number=number)
    per_call = [r / number for r in runs]
    return {"min_s": min(per_call), "median_s": statistics.median(per_call)}


def _number_for(n: int) -> int:
    # Keep each measurement in a reasonable time budget for the slow loop.
    return max(1, 20_000 // max(n, 1))


def run_benchmark(sizes=DEFAULT_SIZES, repeat: int = 5, seed: int = 42) -> list[dict]:
    rows = []
    for n in sizes:
        arr = field_to_array(generate_tickets(n, seed=seed), "resolution_hours")
        as_list = arr.tolist()
        vec, loop = summary_metrics(arr), summary_metrics_loop(as_list)
        if not results_match(vec, loop):
            raise AssertionError(f"results differ at n={n}: {vec} vs {loop}")
        number = _number_for(n)
        t_vec = time_call(summary_metrics, arr, repeat, number)
        t_loop = time_call(summary_metrics_loop, as_list, repeat, number)
        rows.append(
            {
                "n": n,
                "missing": vec["missing"],
                "repeat": repeat,
                "number": number,
                "loop_min_s": t_loop["min_s"],
                "loop_median_s": t_loop["median_s"],
                "vectorized_min_s": t_vec["min_s"],
                "vectorized_median_s": t_vec["median_s"],
                "ratio_loop_over_vectorized": t_loop["min_s"] / t_vec["min_s"],
                "results_match": True,
            }
        )
    return rows


def environment() -> dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
    }


def to_markdown(rows: list[dict], env: dict[str, str], seed: int) -> str:
    lines = [
        "# Benchmark: loop vs vectorized `summary_metrics`",
        "",
        "Command: `python -m ticket_analytics.benchmark`",
        f"Data: `generate_tickets(n, seed={seed})` -> `resolution_hours` (~10% NaN).",
        "Timing: `timeit.repeat`; per-call **min** (and median) over `repeat` runs of `number` calls.",
        "",
        "Environment: " + ", ".join(f"{k}={v}" for k, v in env.items()),
        "",
        "| n | missing | repeat x number | loop min (ms) | loop median (ms) "
        "| vectorized min (ms) | vectorized median (ms) | loop / vectorized | results match |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['n']:,} | {r['missing']:,} | {r['repeat']} x {r['number']} "
            f"| {r['loop_min_s'] * 1e3:.4f} | {r['loop_median_s'] * 1e3:.4f} "
            f"| {r['vectorized_min_s'] * 1e3:.4f} | {r['vectorized_median_s'] * 1e3:.4f} "
            f"| {r['ratio_loop_over_vectorized']:.1f}x | {'yes' if r['results_match'] else 'NO'} |"
        )
    lines += [
        "",
        "Notes:",
        "- Ratios are specific to this machine and run; re-run the command to reproduce.",
        "- At small n, NumPy's fixed per-call overhead (validation, array allocation,"
        " percentile setup) dominates, so the advantage shrinks or reverses.",
        "- Both implementations sort the data (median/p90), so neither is O(n) overall.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=list(DEFAULT_SIZES))
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    rows = run_benchmark(args.sizes, repeat=args.repeat, seed=args.seed)
    env = environment()
    md = to_markdown(rows, env, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "benchmark.md").write_text(md, encoding="utf-8")
    (args.out / "benchmark.json").write_text(
        json.dumps({"environment": env, "seed": args.seed, "rows": rows}, indent=2),
        encoding="utf-8",
    )
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
