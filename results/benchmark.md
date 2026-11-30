# Benchmark: loop vs vectorized `summary_metrics`

Command: `python -m ticket_analytics.benchmark`
Data: `generate_tickets(n, seed=42)` -> `resolution_hours` (~10% NaN).
Timing: `timeit.repeat`; per-call **min** (and median) over `repeat` runs of `number` calls.

Environment: python=3.12.10, numpy=2.3.5, platform=Windows-11-10.0.26300-SP0, machine=ARM64, processor=ARMv8 (64-bit) Family 8 Model 1 Revision 201, Qualcomm Technologies Inc

| n | missing | repeat x number | loop min (ms) | loop median (ms) | vectorized min (ms) | vectorized median (ms) | loop / vectorized | results match |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 100 | 12 | 5 x 200 | 0.0495 | 0.0498 | 0.0689 | 0.0691 | 0.7x | yes |
| 1,000 | 107 | 5 x 20 | 0.5417 | 0.5457 | 0.0825 | 0.0826 | 6.6x | yes |
| 10,000 | 1,019 | 5 x 2 | 5.8987 | 5.9559 | 0.2960 | 0.2989 | 19.9x | yes |
| 100,000 | 10,134 | 5 x 1 | 62.5486 | 62.7579 | 2.4728 | 2.4928 | 25.3x | yes |

Notes:
- Ratios are specific to this machine and run; re-run the command to reproduce.
- At small n, NumPy's fixed per-call overhead (validation, array allocation, percentile setup) dominates, so the advantage shrinks or reverses.
- Both implementations sort the data (median/p90), so neither is O(n) overall.
