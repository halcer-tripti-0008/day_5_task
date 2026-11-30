# Day 05 Report — NumPy Fundamentals

## Technical viva

**1. What does an array's `shape` tell you?**
It gives the number of elements along each axis, as a tuple. `len(shape)` is `ndim` and
the product of the sizes is `size`. For example, `tickets_to_matrix(1000 tickets)` has shape
`(1000, 5)`: 1000 rows (tickets, axis 0) × 5 columns (fields, axis 1). `matrix[0]` has
shape `(5,)` (one ticket) and `matrix[:, [0]]` has shape `(1000, 1)` (a 2-D column). Shape tells you
which operations are compatible. It does not tell you the dtype or the memory layout (strides).

**2. Explain broadcasting with a concrete example.**
Take `matrix - column_means`, which is `(1000, 5) - (5,)`. NumPy aligns shapes from the right.
`(5,)` is treated as `(1, 5)`, and the size-1 axis is virtually stretched to 1000 rows
(stride 0, no copy), so every ticket's fields have their column's mean subtracted. Rule: each pair of dimensions,
compared from the right, must be equal or 1. `(1000, 5) - (1000,)` fails because
1000 is aligned with 5. The fix is `v[:, np.newaxis]` → `(1000, 1)`.

**3. Python list vs NumPy array?**
A list holds pointers to separate Python objects, each of which can have a different type, and it can grow cheaply.
An ndarray is one contiguous, typed block of memory (e.g. 8 bytes per float64) with
a fixed size and a single dtype. Operations on it run in compiled loops with no per-element
interpreter overhead. Arithmetic also behaves differently: `list * 2` repeats the list, while `array * 2` multiplies every element.
Slicing an array returns a *view* (shared memory), while slicing a list returns a copy.

**4. What does the `axis` argument mean?**
It is the axis that gets *collapsed* (reduced over). For a `(n_tickets, n_fields)` matrix,
`mean(axis=0)` collapses the rows and gives one value per field, shape `(n_fields,)`.
`mean(axis=1)` collapses the columns and gives one value per ticket, shape `(n_tickets,)`.
`keepdims=True` keeps the reduced axis as size 1, so the result broadcasts back
against the original (e.g. for row-wise normalisation).

**5. Why can floating-point calculations appear imprecise?**
Floats are binary fractions with 53 significant bits. Most decimals, like 0.1, can't be
represented exactly, so `0.1 + 0.2 == 0.30000000000000004`. Every operation rounds, and
rounding errors accumulate or get amplified. Adding a small number to a huge one loses it
(`1e16 + 1 - 1e16 == 0` with naive summation, while `math.fsum` gives `1.0`). float32
accumulates error faster than float64. Summation order also matters, which is why NumPy's pairwise sum
and the `fsum` loop differ by about 1e-15. So compare floats with `np.isclose` / `assert_allclose`,
never with `==`.

## Daily report

- **Topics learned:** ndarray shape, dtype, itemsize and strides; views vs copies; slicing, boolean
  masks vs fancy indexing; reshape, transpose and concatenate; axis reductions with `keepdims`;
  broadcasting rules; NaN semantics; floating-point rounding and compensated summation; seeded,
  reproducible random data; benchmarking with `timeit`.
- **What I can explain without notes:** the five viva answers above, the broadcasting table in the
  README, and why missing values force float64.
- **Implementation completed:** Tasks A–D. `ticket_analytics/arrays.py`, `metrics.py`,
  `benchmark.py`, `demo.py`, and 107 tests.
- **Tests/experiment results:** `107 passed` (results/test_output.txt). The benchmark goes from 0.7x
  (loop faster) at n=100 to 25.3x at n=100,000, and the results match at every size (results/benchmark.md).
- **One bug or challenge and its root cause:**
  1. The test "naive sum loses the 1.0 in `[1e16, 1, -1e16]`" failed: `sum()` returned `1.0`.
     Root cause: since Python 3.12, the built-in `sum()` uses compensated (Neumaier)
     summation for floats. Fix: the test now uses an explicit `total += x` loop (and NumPy's
     `sum`) to show the naive behaviour, and the change is noted in a comment. Reran: passed.
  2. `np.random.default_rng` raised `ImportError: DLL load failed ... An Application Control
     policy has blocked this file` (`_pcg64` / `_mt19937`). Root cause: the Windows Smart App Control policy
     blocks those unsigned extension DLLs (it also blocks all of the pre-installed NumPy 2.5.5).
     Fix: a fresh venv with NumPy 2.3.5 (core DLLs allowed), and seeded stdlib `random.Random` for
     generating synthetic test data.
- **One design decision and why:** `±inf` raises instead of being treated like NaN. NaN is a known,
  legitimate state ("ticket still open"), while infinity is corrupt data. Ignoring it would hide a
  data bug, and including it would make the mean `inf`.
- **Blocker and what I tried:** the Application Control DLL block. I tried NumPy 2.5.5 (fully blocked)
  and 2.3.3, 2.3.4, 2.3.5 and 2.4.0 in clean venvs (core works, `numpy.random` is blocked in all of them). I worked around it
  as described above. A permanent fix would be an admin allow-rule or turning Smart App Control off.
- **Tomorrow's plan:** Day 06. Move the ticket metrics onto pandas DataFrames and compare them with these
  NumPy results.
