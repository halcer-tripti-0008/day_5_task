# Day 05 — NumPy Fundamentals: ticket analytics numerical utilities

Numerical analysis utilities for the ticket analytics module: building arrays
from ticket fields, vectorized summary metrics (checked against an independent
loop implementation), deliberate edge-case handling, and a reproducible
loop-vs-vectorized benchmark.

## Layout

```
ticket_analytics/
  arrays.py      Task A  ticket dicts -> float64 arrays, describe, boolean-mask filtering, seeded data generator
  metrics.py     Task B/C summary metrics (vectorized + loop reference), column means, z-score,
                          weighted score, SLA breach rate, broadcasting checks, edge-case policy
  benchmark.py   Task D  timeit-based loop vs vectorized comparison -> results/benchmark.{md,json}
demo.py                  shape/dtype predictions vs actuals, broadcasting and float examples
tests/                   107 pytest tests (arrays, metrics, edge cases, broadcasting, benchmark)
results/                 test_output.txt, demo_output.txt, benchmark.md, benchmark.json (actual output)
REPORT.md                technical viva answers + daily report
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install --only-binary=:all: numpy==2.3.5 pytest
.\.venv\Scripts\python -m pytest -v                    # run tests
.\.venv\Scripts\python demo.py                         # concept walk-through
.\.venv\Scripts\python -m ticket_analytics.benchmark   # regenerate results/benchmark.*
```

(Other NumPy >= 1.26 versions work too; 2.3.5 is the version the results were recorded with.)

## Results (actual)

* **Tests:** `107 passed` — see [`results/test_output.txt`](results/test_output.txt).
  pytest runs with `filterwarnings = error`, so any stray `RuntimeWarning`
  (e.g. "Mean of empty slice") fails the suite.
* **Independent checks:** vectorized `summary_metrics` is compared with
  (a) hand-computed values, (b) the pure-Python `summary_metrics_loop`
  (`math.fsum`, manual percentile), and (c) Python's `statistics` module
  (`fmean`, `pstdev`, `median`, `quantiles(method="inclusive")`).
* **Benchmark** ([`results/benchmark.md`](results/benchmark.md)), Python 3.12.10, NumPy 2.3.5, Windows 11 ARM64 (Snapdragon):

  | n | loop min (ms) | vectorized min (ms) | loop / vectorized |
  |---:|---:|---:|---:|
  | 100 | 0.050 | 0.069 | **0.7x (loop faster)** |
  | 1,000 | 0.54 | 0.083 | 6.6x |
  | 10,000 | 5.9 | 0.30 | 19.9x |
  | 100,000 | 62.5 | 2.47 | 25.3x |

  At n = 100 the loop wins because NumPy's fixed per-call overhead dominates.
  The ratios only describe this machine. Re-run the command to get your own.

## Benchmark method

1. Data comes from `generate_tickets(n, seed=42)` → `resolution_hours` (about 10% NaN).
2. Arrays and lists are built **outside** the timed region, so only the metric computation is timed.
3. Before timing, both implementations must agree within `rtol=1e-9`, otherwise the run aborts.
4. Timing uses `timeit.repeat(repeat=5, number=max(1, 20000 // n))`. The report gives the per-call **minimum** (the run least affected by OS noise) and the median.
5. The environment (Python/NumPy version, OS, CPU) is saved with the results.

## Broadcasting (shape compatibility)

Shapes are compared **right to left**, and a missing leading dimension counts as 1.
Each pair of dimensions must be **equal, or one of them must be 1**. A size-1
dimension is stretched without copying (its stride is 0).

| operation | shapes | result | why |
|---|---|---|---|
| matrix − column means | `(1000, 5)` − `(5,)` | `(1000, 5)` | `(5,)` → `(1, 5)` → stretched over 1000 rows |
| matrix − per-ticket value | `(1000, 5)` − `(1000, 1)` | `(1000, 5)` | the column is stretched over 5 fields |
| every ticket vs every SLA | `(1000, 1)` − `(1, 4)` | `(1000, 4)` | an "outer" operation |
| **error** | `(1000, 5)` − `(1000,)` | ValueError | `(1000,)` aligns with the last axis (5): 1000 ≠ 5 and neither is 1. Fix: `v[:, np.newaxis]` |
| **error** | `(1000, 5)` × `(4,)` | ValueError | 5 ≠ 4 |

`check_broadcastable()` returns the result shape, or a `ValueError` that names
the offending axis. `zscore_columns` and `pairwise_differences` rely on these
rules, and `tests/test_broadcasting.py` checks each one against an explicit loop.

## Design decisions and assumptions

* **float64 everywhere.** It is the only common dtype that can hold `NaN` for missing values. Casting NaN to int64 gives garbage (tested).
* **NaN = missing.** NaN is excluded from statistics and reported as `missing`. **±inf = corrupt data** and raises `ValueError`, because an infinite resolution time is a bug, not a value.
* **Empty or all-missing input is valid.** It returns `count = 0` and NaN statistics, computed explicitly so no `RuntimeWarning` is raised.
* **Strict input types.** Strings and bools are rejected (`TypeError`), so `"3"` is never silently coerced to `3.0`. Boolean masks must have `dtype=bool` and the right shape, because an int "mask" would silently become fancy indexing.
* **Shape mismatches fail loudly.** `weighted_score` and `sla_breach_rate` raise `ValueError` with both shapes in the message.
* **Defined statistics.** `std` is the population std (`ddof=0`). Median and p90 use linear interpolation (NumPy's default `method="linear"`, which matches `statistics.quantiles(method="inclusive")`).
* **Layout.** Rows are tickets (axis 0) and columns are fields (axis 1), the same convention as pandas and scikit-learn.

## Limitations

* **Synthetic data uses Python's `random.Random(seed)`, not `np.random.default_rng`.**
  On the development machine, the Windows Application Control policy (Smart App Control)
  blocks the compiled `numpy.random` DLLs (`_pcg64`, `_mt19937`). This happened with
  NumPy 2.3.3, 2.3.4, 2.3.5 and 2.4.0. The pre-installed NumPy 2.5.5 is blocked entirely.
  The stdlib generator is just as seeded and reproducible. It only produces test input,
  and all analysis is NumPy. On an unrestricted machine, swapping in `np.random.default_rng(seed)` is a small, local change.
* Percentiles are computed by sorting (O(n log n)). Fine for these sizes, but not designed for streaming data.
* The benchmark measures one function on one machine. It is evidence for this setup only, not a general speed-up claim.
* The loop reference uses `math.fsum`, so it is *more* accurate than NumPy's pairwise summation. Comparisons therefore use a tolerance (`rtol=1e-9`) instead of exact equality. The observed differences are around 1e-15 relative (e.g. p90 `26.028000000000002` vs `26.027999999999995`).
