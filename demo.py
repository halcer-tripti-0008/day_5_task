"""Walk-through of Day 05 concepts on ticket data.  Run: python demo.py

Each section prints a *prediction* next to the actual result so shape and
dtype reasoning can be checked, not just observed.
"""

import math

import numpy as np

from ticket_analytics import (
    NUMERIC_FIELDS,
    check_broadcastable,
    column_means,
    describe_array,
    field_to_array,
    filter_by_mask,
    generate_tickets,
    pairwise_differences,
    sla_breach_rate,
    summary_metrics,
    summary_metrics_loop,
    tickets_to_matrix,
    zscore_columns,
)


def section(title):
    print(f"\n=== {title} ===")


def check(label, predicted, actual):
    status = "OK " if predicted == actual else "MISMATCH"
    print(f"[{status}] {label}: predicted {predicted!r}, actual {actual!r}")


tickets = generate_tickets(1_000, seed=42)

section("Task A - arrays from ticket fields")
hours = field_to_array(tickets, "resolution_hours")
matrix = tickets_to_matrix(tickets)
print("fields:", NUMERIC_FIELDS)
print("resolution_hours:", describe_array(hours))
print("matrix:", describe_array(matrix))
check("hours.shape", (1000,), hours.shape)
check("matrix.shape", (1000, 5), matrix.shape)
check("matrix.dtype", "float64", str(matrix.dtype))
check("matrix.T.shape", (5, 1000), matrix.T.shape)
check("matrix[:10, 1:3].shape (slice)", (10, 2), matrix[:10, 1:3].shape)
check("matrix[0].shape (one ticket)", (5,), matrix[0].shape)
check("matrix[:, [0]].shape (keep 2-D)", (1000, 1), matrix[:, [0]].shape)
check("matrix.reshape(-1).shape", (5000,), matrix.reshape(-1).shape)
check("concatenate rows shape", (2000, 5), np.concatenate([matrix, matrix], axis=0).shape)
check("matrix.mean(axis=0).shape", (5,), matrix.mean(axis=0).shape)
check("matrix.mean(axis=1).shape", (1000,), matrix.mean(axis=1).shape)
print("int list -> dtype:", np.array([1, 2, 3]).dtype, "| with None -> dtype:",
      np.array([1, None, 3], dtype=float).dtype)

section("Boolean masks / filtering")
priority = matrix[:, 0]
critical = priority == 1
print("mask:", describe_array(critical))
crit_rows = filter_by_mask(matrix, critical)
print(f"critical tickets: {crit_rows.shape[0]} rows, shape {crit_rows.shape}")
open_mask = np.isnan(hours)
print(f"open tickets (NaN resolution): {int(open_mask.sum())}")
slow = hours[(hours > 24) & ~open_mask]
print(f"resolved in > 24h: {slow.size}")

section("Task B - vectorized vs loop summary")
vec = summary_metrics(hours)
loop = summary_metrics_loop(hours.tolist())
for k in vec:
    print(f"{k:>8}: vectorized={vec[k]:<22} loop={loop[k]}")
print("column means (NaN ignored):", np.round(column_means(matrix), 3))
print("SLA:", sla_breach_rate(hours, priority.astype(int), {1: 8, 2: 16, 3: 24, 4: 48}))

section("Broadcasting")
print("(1000, 5) with (5,)   ->", check_broadcastable((1000, 5), (5,)))
print("(1000, 1) with (1, 4) ->", check_broadcastable((1000, 1), (1, 4)))
try:
    check_broadcastable((1000, 5), (4,))
except ValueError as e:
    print("(1000, 5) with (4,)   -> ValueError:", e)
z = zscore_columns(matrix)
print("z-score shape:", z.shape, "| column means after z-score ~0:",
      np.round(column_means(z), 12) + 0.0)
diffs = pairwise_differences(hours[:3], np.array([8.0, 24.0]))
print("pairwise hours[:3] - [8, 24] shape", diffs.shape, "\n", np.round(diffs, 2))

section("Numerical reasoning")
print("0.1 + 0.2 == 0.3 ?", 0.1 + 0.2 == 0.3, "| repr:", repr(0.1 + 0.2))
print("np.isclose(0.1 + 0.2, 0.3):", bool(np.isclose(0.1 + 0.2, 0.3)))
big = np.array([1e16, 1.0, -1e16])
print("np.sum of [1e16, 1, -1e16]:", big.sum(), "| math.fsum:", math.fsum(big))
print("float32 vs float64 mean of 10M x 0.1:",
      np.full(10_000_000, 0.1, dtype=np.float32).sum(dtype=np.float32) / 1e7,
      np.full(10_000_000, 0.1).mean())
print("same seed -> same tickets:", generate_tickets(50, seed=7) == generate_tickets(50, seed=7),
      "| different seed differs:", generate_tickets(50, seed=7) != generate_tickets(50, seed=8))
print("NaN != NaN:", np.nan != np.nan, "| np.mean with NaN:", np.mean([1.0, np.nan]),
      "| summary ignores NaN:", summary_metrics(np.array([1.0, np.nan]))["mean"])
