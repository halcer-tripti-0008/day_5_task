"""Ticket analytics - numerical analysis utilities (Day 05: NumPy fundamentals)."""

from .arrays import (
    NUMERIC_FIELDS,
    describe_array,
    field_to_array,
    filter_by_mask,
    generate_tickets,
    tickets_to_matrix,
)
from .metrics import (
    check_broadcastable,
    column_means,
    pairwise_differences,
    sla_breach_rate,
    summary_metrics,
    summary_metrics_loop,
    weighted_score,
    zscore_columns,
)

__all__ = [
    "NUMERIC_FIELDS",
    "describe_array",
    "field_to_array",
    "filter_by_mask",
    "generate_tickets",
    "tickets_to_matrix",
    "check_broadcastable",
    "column_means",
    "pairwise_differences",
    "sla_breach_rate",
    "summary_metrics",
    "summary_metrics_loop",
    "weighted_score",
    "zscore_columns",
]
