"""Task A - build NumPy arrays from numeric ticket fields, inspect and filter them.

Conventions used across the module
----------------------------------
* A ticket is a plain ``dict`` (the shape the ticket analytics module already
  works with, e.g. parsed from CSV/JSON).
* Numeric fields are converted to ``float64``.  ``float64`` is chosen on
  purpose: it is the only common dtype that can represent a *missing* value
  (``NaN``).  An ``int64`` array cannot hold ``NaN``.
* A missing value (``None`` or an absent key) becomes ``NaN``.
* Anything that is not a real number (strings, bools, ...) is rejected with a
  ``TypeError`` instead of being silently coerced - ``np.array(["3"], float)``
  would quietly turn the string into ``3.0``, which hides data-quality bugs.
"""

from __future__ import annotations

import math
import numbers
import random
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

#: Numeric ticket fields understood by this module.
NUMERIC_FIELDS: tuple[str, ...] = (
    "priority",                # 1 (critical) .. 4 (low)
    "first_response_minutes",  # minutes until first agent reply
    "resolution_hours",        # hours until resolved (missing if still open)
    "reopen_count",            # how often the ticket was reopened
    "satisfaction",            # CSAT 1..5 (missing if the survey was skipped)
)


def _poisson(rng: random.Random, lam: float) -> int:
    """Knuth's algorithm - fine for the small ``lam`` used here."""
    limit, k, p = math.exp(-lam), 0, rng.random()
    while p > limit:
        k += 1
        p *= rng.random()
    return k


def generate_tickets(n: int, seed: int = 42) -> list[dict[str, Any]]:
    """Generate ``n`` realistic synthetic tickets, reproducibly.

    A dedicated ``random.Random(seed)`` instance is used, so the same seed
    always yields the same tickets and no global random state is touched.
    (The stdlib generator is used instead of ``np.random.default_rng`` because
    the development machine's Windows Application Control policy blocks the
    compiled ``numpy.random`` extension DLLs; see README "Limitations".  The
    data is only test input - all *analysis* is NumPy.)

    About 10% of tickets are still open (``resolution_hours`` is ``None``) and
    about 30% have no satisfaction score.
    """
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    rng = random.Random(seed)

    tickets: list[dict[str, Any]] = []
    for i in range(n):
        priority = rng.choices((1, 2, 3, 4), weights=(0.1, 0.2, 0.4, 0.3))[0]
        # Higher priority (smaller number) -> faster response / resolution.
        first_response = rng.gammavariate(2.0, 15.0 * priority)
        resolution = rng.lognormvariate(math.log(4.0 * priority), 0.6)
        is_open = rng.random() < 0.10
        skipped_survey = rng.random() < 0.30
        tickets.append(
            {
                "ticket_id": f"T-{i:06d}",
                "priority": priority,
                "first_response_minutes": round(first_response, 2),
                "resolution_hours": None if is_open else round(resolution, 2),
                "reopen_count": _poisson(rng, 0.3),
                "satisfaction": None if skipped_survey else rng.randint(1, 5),
            }
        )
    return tickets


def _validated_value(value: Any, field: str, index: int) -> float:
    """Return ``value`` as a float, ``NaN`` for missing, or raise ``TypeError``."""
    if value is None:
        return np.nan
    # bool is a subclass of int in Python - reject it explicitly.
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(
            f"ticket[{index}][{field!r}] must be a real number or None, "
            f"got {type(value).__name__}: {value!r}"
        )
    return float(value)


def field_to_array(tickets: Sequence[Mapping[str, Any]], field: str) -> np.ndarray:
    """Extract one numeric field into a 1-D ``float64`` array of shape ``(n,)``.

    Missing values become ``NaN``.  An empty ticket list gives shape ``(0,)``.
    """
    values = [_validated_value(t.get(field), field, i) for i, t in enumerate(tickets)]
    return np.asarray(values, dtype=np.float64).reshape(len(values))


def tickets_to_matrix(
    tickets: Sequence[Mapping[str, Any]], fields: Iterable[str] = NUMERIC_FIELDS
) -> np.ndarray:
    """Stack several numeric fields into a 2-D ``float64`` matrix.

    Shape is ``(n_tickets, n_fields)``: one row per ticket (axis 0) and one
    column per field (axis 1).  This row=observation / column=feature layout
    is the convention used by pandas and scikit-learn.
    """
    fields = tuple(fields)
    if not fields:
        raise ValueError("at least one field is required")
    columns = [field_to_array(tickets, f) for f in fields]
    # np.column_stack of k arrays with shape (n,) -> (n, k); works for n == 0 too.
    return np.column_stack(columns) if len(tickets) else np.empty((0, len(fields)))


def describe_array(arr: np.ndarray) -> dict[str, Any]:
    """Return the structural facts of an array (no statistics)."""
    arr = np.asarray(arr)
    return {
        "shape": arr.shape,
        "ndim": arr.ndim,
        "size": arr.size,
        "dtype": str(arr.dtype),
        "itemsize": arr.itemsize,        # bytes per element
        "nbytes": arr.nbytes,            # size * itemsize
        "c_contiguous": bool(arr.flags["C_CONTIGUOUS"]),
    }


def filter_by_mask(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Select rows of ``arr`` where ``mask`` is True.

    The mask must be a boolean array whose shape equals ``arr.shape[:mask.ndim]``
    (for a 1-D mask over a 2-D array: one flag per row).  We validate this
    ourselves because an integer array passed by mistake would be treated as
    *fancy indexing* (select by position), silently producing wrong data.
    """
    arr = np.asarray(arr)
    mask = np.asarray(mask)
    if mask.dtype != np.bool_:
        raise TypeError(f"mask must have dtype bool, got {mask.dtype}")
    if mask.ndim == 0 or mask.shape != arr.shape[: mask.ndim]:
        raise ValueError(
            f"mask shape {mask.shape} does not match array shape {arr.shape}"
        )
    return arr[mask]
