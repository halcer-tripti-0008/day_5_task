"""Task B - vectorized metrics checked against hand-computed values,
the loop reference implementation and Python's ``statistics`` module."""

import math
import statistics

import numpy as np
import pytest
from conftest import random_array

from ticket_analytics import (
    column_means,
    field_to_array,
    generate_tickets,
    sla_breach_rate,
    summary_metrics,
    summary_metrics_loop,
    tickets_to_matrix,
    weighted_score,
    zscore_columns,
)
from ticket_analytics.metrics import STAT_KEYS


def assert_stats_close(a, b, rtol=1e-9):
    assert a.keys() == b.keys()
    for k in STAT_KEYS:
        if isinstance(a[k], float) and math.isnan(a[k]):
            assert math.isnan(b[k]), k
        else:
            assert math.isclose(a[k], b[k], rel_tol=rtol, abs_tol=1e-12), (k, a[k], b[k])


class TestSummaryMetricsManual:
    """Values worked out by hand for [2, 4, 4, 4, 5, 5, 7, 9]."""

    DATA = np.array([2, 4, 4, 4, 5, 5, 7, 9], dtype=float)

    def test_hand_computed(self):
        s = summary_metrics(self.DATA)
        assert s["count"] == 8 and s["missing"] == 0
        assert s["mean"] == 5.0                 # 40 / 8
        assert s["std"] == 2.0                  # sqrt(32 / 8)
        assert s["min"] == 2.0 and s["max"] == 9.0
        assert s["median"] == 4.5               # (4 + 5) / 2
        # p90: position (8-1)*0.9 = 6.3 -> 7 + 0.3*(9-7) = 7.6
        assert s["p90"] == pytest.approx(7.6)

    def test_nan_is_excluded_and_counted(self):
        data = np.array([np.nan, 2, 4, 4, np.nan, 4, 5, 5, 7, 9])
        s = summary_metrics(data)
        assert s["count"] == 8 and s["missing"] == 2
        assert s["mean"] == 5.0 and s["std"] == 2.0

    def test_integer_input(self):
        assert summary_metrics(np.array([1, 2, 3]))["mean"] == 2.0
        assert summary_metrics([1, 2, 3])["median"] == 2.0

    def test_returns_python_types(self):
        s = summary_metrics(self.DATA)
        assert type(s["count"]) is int and type(s["mean"]) is float


class TestIndependentChecks:
    @pytest.mark.parametrize("seed, n", [(0, 1), (1, 2), (2, 17), (3, 500), (4, 1999)])
    def test_vectorized_matches_loop(self, seed, n):
        data = np.exp(random_array(seed, n, scale=6.0))          # skewed, like durations
        data[random_array(seed + 100, n) < 0.2] = np.nan
        assert_stats_close(summary_metrics(data), summary_metrics_loop(data.tolist()))

    def test_matches_statistics_module(self):
        hours = field_to_array(generate_tickets(3000), "resolution_hours")
        valid = [h for h in hours.tolist() if not math.isnan(h)]
        s = summary_metrics(hours)
        assert s["count"] == len(valid)
        assert s["mean"] == pytest.approx(statistics.fmean(valid), rel=1e-12)
        assert s["std"] == pytest.approx(statistics.pstdev(valid), rel=1e-12)
        assert s["median"] == pytest.approx(statistics.median(valid), rel=1e-12)
        # statistics.quantiles(method="inclusive") == linear interpolation.
        p90 = statistics.quantiles(valid, n=10, method="inclusive")[-1]
        assert s["p90"] == pytest.approx(p90, rel=1e-12)

    def test_percentiles_match_numpy_on_odd_and_even_lengths(self):
        for n in (1, 2, 3, 10, 11):
            data = np.arange(n, dtype=float) ** 1.5
            loop = summary_metrics_loop(data.tolist())
            assert loop["median"] == pytest.approx(np.percentile(data, 50))
            assert loop["p90"] == pytest.approx(np.percentile(data, 90))


class TestColumnMeans:
    def test_axis0_shape_and_values(self):
        m = np.array([[1.0, 10.0], [3.0, np.nan], [5.0, 30.0]])
        out = column_means(m)
        assert out.shape == (2,)
        np.testing.assert_allclose(out, [3.0, 20.0])

    def test_matches_nanmean(self):
        m = tickets_to_matrix(generate_tickets(1000))
        np.testing.assert_allclose(column_means(m), np.nanmean(m, axis=0), rtol=1e-12)


class TestZScore:
    def test_columns_are_standardised(self):
        m = tickets_to_matrix(generate_tickets(1000))
        z = zscore_columns(m)
        assert z.shape == m.shape
        np.testing.assert_array_equal(np.isnan(z), np.isnan(m))  # NaN preserved
        np.testing.assert_allclose(np.nanmean(z, axis=0), 0, atol=1e-12)
        np.testing.assert_allclose(np.nanstd(z, axis=0), 1, rtol=1e-12)

    def test_matches_explicit_loop(self):
        m = np.array([[1.0, 2.0], [3.0, 6.0], [5.0, 10.0]])
        z = zscore_columns(m)
        for j in range(m.shape[1]):
            col = m[:, j].tolist()
            mu, sd = statistics.fmean(col), statistics.pstdev(col)
            for i in range(m.shape[0]):
                assert z[i, j] == pytest.approx((m[i, j] - mu) / sd)

    def test_constant_column_gives_zero(self):
        z = zscore_columns(np.array([[1.0, 7.0], [2.0, 7.0], [3.0, 7.0]]))
        np.testing.assert_array_equal(z[:, 1], [0.0, 0.0, 0.0])


class TestWeightedScore:
    def test_matches_manual(self):
        m = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        out = weighted_score(m, [0.5, 1.0, 2.0])
        assert out.shape == (2,)
        np.testing.assert_allclose(out, [0.5 + 2 + 6, 2 + 5 + 12])

    def test_nan_row_gives_nan(self):
        out = weighted_score(np.array([[1.0, np.nan], [1.0, 1.0]]), [1, 1])
        assert math.isnan(out[0]) and out[1] == 2.0


class TestSlaBreachRate:
    SLA = {1: 4, 2: 8, 3: 24, 4: 48}

    def test_manual(self):
        hours = np.array([5.0, 3.0, np.nan, 30.0, 10.0])
        prio = np.array([1, 1, 2, 3, 4])
        # breaches: 5>4 yes, 3>4 no, open, 30>24 yes, 10>48 no
        assert sla_breach_rate(hours, prio, self.SLA) == {
            "resolved": 4, "open": 1, "breached": 2, "breach_rate": 0.5,
        }

    def test_matches_loop_on_generated_data(self):
        tickets = generate_tickets(2000, seed=3)
        hours = field_to_array(tickets, "resolution_hours")
        prio = field_to_array(tickets, "priority").astype(int)
        resolved = [t for t in tickets if t["resolution_hours"] is not None]
        breached = sum(t["resolution_hours"] > self.SLA[t["priority"]] for t in resolved)
        out = sla_breach_rate(hours, prio, self.SLA)
        assert out["resolved"] == len(resolved)
        assert out["breached"] == breached
        assert out["breach_rate"] == pytest.approx(breached / len(resolved))

    def test_boundary_equal_to_sla_is_not_a_breach(self):
        out = sla_breach_rate(np.array([4.0]), np.array([1]), self.SLA)
        assert out["breached"] == 0
