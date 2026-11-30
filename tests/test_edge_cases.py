"""Task C - empty arrays, missing values and incompatible shapes.

pytest is configured with ``filterwarnings = error`` (pyproject.toml), so any
RuntimeWarning such as "Mean of empty slice" makes these tests fail.
"""

import math

import numpy as np
import pytest

from ticket_analytics import (
    column_means,
    pairwise_differences,
    sla_breach_rate,
    summary_metrics,
    summary_metrics_loop,
    weighted_score,
    zscore_columns,
)

NAN_STATS = ("mean", "std", "min", "max", "median", "p90")


class TestEmptyAndAllMissing:
    @pytest.mark.parametrize("func", [summary_metrics, summary_metrics_loop])
    @pytest.mark.parametrize(
        "data, missing",
        [(np.array([]), 0), ([], 0), (np.array([np.nan, np.nan]), 2)],
        ids=["empty-array", "empty-list", "all-nan"],
    )
    def test_no_valid_values(self, func, data, missing):
        s = func(data)
        assert s["count"] == 0 and s["missing"] == missing
        assert all(math.isnan(s[k]) for k in NAN_STATS)

    def test_plain_numpy_would_warn(self):
        # Documents *why* summary_metrics handles empties explicitly.
        with pytest.warns(RuntimeWarning):
            np.nanmean(np.array([np.nan]))

    def test_single_value(self):
        s = summary_metrics(np.array([3.0]))
        assert s["count"] == 1
        assert s["mean"] == s["min"] == s["max"] == s["median"] == s["p90"] == 3.0
        assert s["std"] == 0.0

    def test_column_means_empty_and_all_nan_column(self):
        np.testing.assert_array_equal(np.isnan(column_means(np.empty((0, 3)))), [True] * 3)
        out = column_means(np.array([[1.0, np.nan], [3.0, np.nan]]))
        assert out[0] == 2.0 and math.isnan(out[1])

    def test_zscore_all_nan_column(self):
        z = zscore_columns(np.array([[1.0, np.nan], [3.0, np.nan]]))
        np.testing.assert_allclose(z[:, 0], [-1.0, 1.0])
        assert np.isnan(z[:, 1]).all()

    def test_zscore_empty(self):
        assert zscore_columns(np.empty((0, 2))).shape == (0, 2)

    def test_sla_no_resolved_tickets(self):
        out = sla_breach_rate(np.array([np.nan]), np.array([1]), {1: 4})
        assert out["resolved"] == 0 and out["open"] == 1 and math.isnan(out["breach_rate"])

    def test_sla_empty(self):
        out = sla_breach_rate(np.array([]), np.array([], dtype=int), {1: 4})
        assert out["resolved"] == 0 and math.isnan(out["breach_rate"])

    def test_weighted_score_empty(self):
        assert weighted_score(np.empty((0, 2)), [1, 2]).shape == (0,)


class TestInvalidValues:
    @pytest.mark.parametrize("func", [summary_metrics, summary_metrics_loop])
    @pytest.mark.parametrize("bad", [np.inf, -np.inf])
    def test_infinite_rejected(self, func, bad):
        with pytest.raises(ValueError, match="infinite"):
            func(np.array([1.0, bad]))

    @pytest.mark.parametrize("bad", [np.array(["1", "2"]), np.array([True, False]),
                                     np.array([1, None], dtype=object)])
    def test_non_numeric_dtype_rejected(self, bad):
        with pytest.raises(TypeError, match="numeric"):
            summary_metrics(bad)

    def test_nan_weights_rejected(self):
        with pytest.raises(ValueError, match="NaN"):
            weighted_score(np.ones((2, 2)), [1, np.nan])

    def test_unknown_priority_rejected(self):
        with pytest.raises(ValueError, match=r"no SLA defined for priority \[5\]"):
            sla_breach_rate(np.array([1.0, 2.0]), np.array([1, 5]), {1: 4})

    def test_negative_sla_key_rejected(self):
        with pytest.raises(ValueError, match="non-negative"):
            sla_breach_rate(np.array([1.0]), np.array([-1]), {-1: 4})

    def test_float_priority_rejected(self):
        with pytest.raises(TypeError, match="integers"):
            sla_breach_rate(np.array([1.0]), np.array([1.5]), {1: 4})


class TestIncompatibleShapes:
    @pytest.mark.parametrize("bad", [np.zeros((2, 2)), np.float64(1.0)])
    def test_summary_requires_1d(self, bad):
        with pytest.raises(ValueError, match="must be 1-D"):
            summary_metrics(bad)

    def test_column_means_requires_2d(self):
        with pytest.raises(ValueError, match="must be 2-D"):
            column_means(np.zeros(3))

    def test_weighted_score_wrong_length(self):
        with pytest.raises(ValueError, match=r"3 columns but weights \(2,\) has 2"):
            weighted_score(np.ones((4, 3)), [1, 2])

    def test_weighted_score_2d_weights(self):
        with pytest.raises(ValueError, match="must be 1-D"):
            weighted_score(np.ones((4, 3)), np.ones((3, 1)))

    def test_sla_length_mismatch(self):
        with pytest.raises(ValueError, match="shape"):
            sla_breach_rate(np.array([1.0, 2.0]), np.array([1]), {1: 4})

    def test_pairwise_requires_1d(self):
        with pytest.raises(ValueError):
            pairwise_differences(np.ones((2, 2)), np.ones(2))
