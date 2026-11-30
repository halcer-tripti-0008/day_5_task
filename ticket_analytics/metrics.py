"""Task B/C - vectorized summary metrics, a loop reference, and edge cases.

Missing-value policy
--------------------
* ``NaN`` means *missing* and is excluded from every statistic; the number of
  excluded values is reported as ``missing``.
* ``+inf`` / ``-inf`` are not "missing", they are corrupt data (a ticket cannot
  take infinitely long).  They raise ``ValueError`` instead of silently
  turning the mean into ``inf``.
* An empty input (or all values missing) is valid: ``count == 0`` and every
  statistic is ``NaN``.  This is computed explicitly, so NumPy never emits a
  "Mean of empty slice" ``RuntimeWarning``.

Statistics definitions (identical in the vectorized and loop versions)
---------------------------------------------------------------------
* ``std`` is the *population* standard deviation (``ddof=0``).
* ``median`` / ``p90`` use linear interpolation between closest ranks - the
  default ``method="linear"`` of ``np.percentile``.
"""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np

STAT_KEYS = ("count", "missing", "mean", "std", "min", "max", "median", "p90")


# --------------------------------------------------------------------------- #
# Input validation shared by the vectorized functions
# --------------------------------------------------------------------------- #
def _as_float_array(values, *, ndim: int, name: str = "values") -> np.ndarray:
    """Convert to ``float64`` and validate dimensionality and dtype kind."""
    arr = np.asarray(values)
    # Accept ints/unsigned/floats only.  Empty Python lists come in as float64.
    if arr.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be numeric (int or float), got dtype {arr.dtype}")
    if arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D, got shape {arr.shape}")
    arr = arr.astype(np.float64, copy=False)
    if np.isinf(arr).any():
        raise ValueError(f"{name} contains infinite values")
    return arr


def _nan_stats() -> dict[str, float]:
    return {k: math.nan for k in STAT_KEYS if k not in ("count", "missing")}


# --------------------------------------------------------------------------- #
# Task B - summary metrics
# --------------------------------------------------------------------------- #
def summary_metrics(values) -> dict[str, float]:
    """Vectorized summary of a 1-D numeric array, ignoring ``NaN``."""
    arr = _as_float_array(values, ndim=1)
    valid = arr[~np.isnan(arr)]          # boolean mask, no Python loop
    result: dict[str, float] = {"count": int(valid.size), "missing": int(arr.size - valid.size)}
    if valid.size == 0:
        result.update(_nan_stats())
        return result
    median, p90 = np.percentile(valid, [50, 90])
    result.update(
        mean=float(valid.mean()),
        std=float(valid.std()),           # ddof=0
        min=float(valid.min()),
        max=float(valid.max()),
        median=float(median),
        p90=float(p90),
    )
    return result


def _percentile_loop(sorted_values: list[float], q: float) -> float:
    """Linear-interpolation percentile on an already sorted list."""
    pos = (len(sorted_values) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac


def summary_metrics_loop(values) -> dict[str, float]:
    """Reference implementation with plain Python loops - no NumPy maths.

    It exists only as an *independent check* of ``summary_metrics``.  Sums use
    ``math.fsum`` (exactly rounded), so differences against NumPy are pure
    floating-point rounding, which the tests bound with a tolerance.
    """
    valid: list[float] = []
    missing = 0
    for v in values:
        v = float(v)
        if math.isnan(v):
            missing += 1
            continue
        if math.isinf(v):
            raise ValueError("values contains infinite values")
        valid.append(v)

    result: dict[str, float] = {"count": len(valid), "missing": missing}
    if not valid:
        result.update(_nan_stats())
        return result

    n = len(valid)
    mean = math.fsum(valid) / n
    var = math.fsum((v - mean) ** 2 for v in valid) / n
    lo = hi = valid[0]
    for v in valid:
        if v < lo:
            lo = v
        if v > hi:
            hi = v
    ordered = sorted(valid)
    result.update(
        mean=mean,
        std=math.sqrt(var),
        min=lo,
        max=hi,
        median=_percentile_loop(ordered, 50),
        p90=_percentile_loop(ordered, 90),
    )
    return result


def column_means(matrix) -> np.ndarray:
    """Per-column mean of a 2-D ``(n_tickets, n_fields)`` matrix, ignoring ``NaN``.

    ``axis=0`` means "collapse axis 0 (the rows)", so the result has one value
    per column: shape ``(n_fields,)``.  A column with no valid values gives
    ``NaN`` (computed explicitly to avoid ``np.nanmean``'s RuntimeWarning).
    """
    m = _as_float_array(matrix, ndim=2, name="matrix")
    valid = ~np.isnan(m)                               # (n, k) bool
    counts = valid.sum(axis=0)                         # (k,)
    sums = np.where(valid, m, 0.0).sum(axis=0)         # (k,)
    out = np.full(m.shape[1], np.nan)
    np.divide(sums, counts, out=out, where=counts > 0)
    return out


# --------------------------------------------------------------------------- #
# Broadcasting utilities
# --------------------------------------------------------------------------- #
def check_broadcastable(*shapes: tuple[int, ...]) -> tuple[int, ...]:
    """Return the broadcast result shape or raise an explanatory ``ValueError``.

    Rule: align shapes from the *right*; each pair of dimensions must be equal
    or one of them must be 1.  Missing leading dimensions count as 1.
    """
    try:
        return np.broadcast_shapes(*shapes)
    except ValueError:
        width = max(len(s) for s in shapes)
        padded = [(1,) * (width - len(s)) + tuple(s) for s in shapes]
        for axis in range(width):
            dims = {p[axis] for p in padded} - {1}
            if len(dims) > 1:
                raise ValueError(
                    f"shapes {', '.join(map(str, shapes))} are not broadcast-compatible: "
                    f"axis {axis - width} (counted from the right) has sizes "
                    f"{sorted(dims)}; sizes must be equal or 1"
                ) from None
        raise  # pragma: no cover - np.broadcast_shapes failed for another reason


def zscore_columns(matrix) -> np.ndarray:
    """Standardise every column: ``(x - column_mean) / column_std``.

    Broadcasting: ``(n, k) - (k,)`` -> ``(k,)`` is treated as ``(1, k)`` and
    stretched over the ``n`` rows, so no loop or copy of the means is needed.
    ``NaN`` stays ``NaN``.  A constant column (std == 0) yields 0.0 instead of a
    division-by-zero ``NaN``/``inf``.
    """
    m = _as_float_array(matrix, ndim=2, name="matrix")
    means = column_means(m)                                    # (k,)
    valid = ~np.isnan(m)
    counts = valid.sum(axis=0)
    sq_dev = np.where(valid, (m - means) ** 2, 0.0)            # (n,k) - (k,)
    var = np.full(m.shape[1], np.nan)
    np.divide(sq_dev.sum(axis=0), counts, out=var, where=counts > 0)
    std = np.sqrt(var)                                         # (k,)
    centred = m - means                                        # broadcast
    out = np.zeros_like(m)
    np.divide(centred, std, out=out, where=std > 0)            # broadcast
    out[np.isnan(m)] = np.nan
    return out


def weighted_score(matrix, weights) -> np.ndarray:
    """Weighted sum per ticket: ``matrix @ weights`` -> shape ``(n,)``.

    ``weights`` must have exactly one entry per column.  ``NaN`` in a row makes
    that row's score ``NaN`` (a partial score would be misleading).
    """
    m = _as_float_array(matrix, ndim=2, name="matrix")
    w = _as_float_array(weights, ndim=1, name="weights")
    if np.isnan(w).any():
        raise ValueError("weights must not contain NaN")
    if w.shape[0] != m.shape[1]:
        raise ValueError(
            f"incompatible shapes: matrix {m.shape} has {m.shape[1]} columns "
            f"but weights {w.shape} has {w.shape[0]} entries"
        )
    return m @ w


def pairwise_differences(a, b) -> np.ndarray:
    """All pairwise differences ``a[i] - b[j]`` as an ``(len(a), len(b))`` matrix.

    Broadcasting ``(n, 1) - (1, m)`` -> ``(n, m)`` - the classic "outer"
    operation.  Used e.g. to compare every ticket against every SLA target.
    """
    a = _as_float_array(a, ndim=1, name="a")
    b = _as_float_array(b, ndim=1, name="b")
    return a[:, np.newaxis] - b[np.newaxis, :]


def sla_breach_rate(
    resolution_hours, priority, sla_hours_by_priority: Mapping[int, float]
) -> dict[str, float]:
    """Fraction of *resolved* tickets that exceeded their priority's SLA.

    Vectorized lookup: an array of SLA targets is indexed with the priority
    array (fancy indexing), giving one target per ticket in a single step.
    Open tickets (``NaN`` resolution) are excluded and counted as ``open``.
    """
    hours = _as_float_array(resolution_hours, ndim=1, name="resolution_hours")
    prio = np.asarray(priority)
    if prio.shape != hours.shape:
        raise ValueError(
            f"resolution_hours shape {hours.shape} != priority shape {prio.shape}"
        )
    if prio.size and prio.dtype.kind not in "iu":
        raise TypeError(f"priority must be integers, got dtype {prio.dtype}")
    prio = prio.astype(np.int64, copy=False)
    if any(not isinstance(p, (int, np.integer)) or p < 0 for p in sla_hours_by_priority):
        # Negative keys would silently wrap around in the lookup array below.
        raise ValueError("SLA priorities must be non-negative integers")
    unknown = np.setdiff1d(np.unique(prio), list(sla_hours_by_priority))
    if unknown.size:
        raise ValueError(f"no SLA defined for priority {unknown.tolist()}")

    lookup = np.full(max(sla_hours_by_priority, default=0) + 1, np.nan)
    for p, target in sla_hours_by_priority.items():
        lookup[p] = target
    targets = lookup[prio]                     # (n,) via fancy indexing

    resolved = ~np.isnan(hours)
    breached = (hours > targets) & resolved
    n_resolved = int(resolved.sum())
    return {
        "resolved": n_resolved,
        "open": int(hours.size - n_resolved),
        "breached": int(breached.sum()),
        "breach_rate": float(breached.sum() / n_resolved) if n_resolved else math.nan,
    }
