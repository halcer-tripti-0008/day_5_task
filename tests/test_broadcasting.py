"""Broadcasting rules, axis semantics and floating-point behaviour."""

import math

import numpy as np
import pytest
from conftest import random_array

from ticket_analytics import check_broadcastable, pairwise_differences


class TestBroadcastRules:
    @pytest.mark.parametrize(
        "shapes, expected",
        [
            (((1000, 5), (5,)), (1000, 5)),        # (5,) -> (1, 5) -> (1000, 5)
            (((1000, 5), (1000, 1)), (1000, 5)),   # column vector stretched over columns
            (((1000, 1), (1, 4)), (1000, 4)),      # outer operation
            (((3,), ()), (3,)),                    # scalar broadcasts to anything
            (((2, 1, 4), (3, 1)), (2, 3, 4)),      # 3-D: aligned from the right
            (((0, 5), (5,)), (0, 5)),              # empty arrays broadcast too
        ],
    )
    def test_compatible(self, shapes, expected):
        assert check_broadcastable(*shapes) == expected
        # independent check: actually perform the operation
        arrays = [np.ones(s) for s in shapes]
        assert sum(arrays[1:], arrays[0]).shape == expected

    @pytest.mark.parametrize(
        "shapes, axis",
        [(((1000, 5), (4,)), -1), (((1000, 5), (1000,)), -1), (((2, 3), (4, 3)), -2)],
    )
    def test_incompatible_explained(self, shapes, axis):
        with pytest.raises(ValueError, match=rf"axis {axis} .* sizes must be equal or 1"):
            check_broadcastable(*shapes)
        with pytest.raises(ValueError):  # numpy agrees
            np.ones(shapes[0]) + np.ones(shapes[1])

    def test_common_mistake_1d_row_vs_column(self):
        # Subtracting per-ticket values (n,) from an (n, k) matrix fails...
        m, per_row = np.ones((4, 3)), np.arange(4.0)
        with pytest.raises(ValueError):
            m - per_row
        # ...the fix is to make it an explicit column (n, 1).
        assert (m - per_row[:, np.newaxis]).shape == (4, 3)

    def test_broadcasting_matches_loop(self):
        m, means = random_array(0, 50, 4), random_array(1, 4)
        vec = m - means
        loop = np.empty_like(m)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                loop[i, j] = m[i, j] - means[j]
        np.testing.assert_array_equal(vec, loop)

    def test_broadcast_is_virtual_not_copied(self):
        view = np.broadcast_to(np.arange(5.0), (1000, 5))
        assert view.strides[0] == 0        # every row points at the same memory
        assert not view.flags.writeable


class TestPairwise:
    def test_shape_and_values(self):
        out = pairwise_differences(np.array([1.0, 5.0, 10.0]), np.array([4.0, 8.0]))
        assert out.shape == (3, 2)
        np.testing.assert_array_equal(out, [[-3, -7], [1, -3], [6, 2]])

    def test_empty(self):
        assert pairwise_differences(np.array([]), np.array([1.0])).shape == (0, 1)


class TestAxis:
    def test_axis_semantics(self):
        m = np.array([[1, 2, 3], [4, 5, 6]])
        np.testing.assert_array_equal(m.sum(axis=0), [5, 7, 9])    # collapse rows
        np.testing.assert_array_equal(m.sum(axis=1), [6, 15])      # collapse columns
        assert m.sum() == 21
        assert m.sum(axis=1, keepdims=True).shape == (2, 1)
        # keepdims result broadcasts straight back against the original
        np.testing.assert_allclose(m / m.sum(axis=1, keepdims=True), [[1/6, 2/6, 3/6], [4/15, 5/15, 6/15]])


class TestFloatingPoint:
    def test_binary_representation_error(self):
        assert 0.1 + 0.2 != 0.3
        assert math.isclose(0.1 + 0.2, 0.3)
        assert np.isclose(0.1 + 0.2, 0.3)

    def test_catastrophic_cancellation(self):
        data = [1e16, 1.0, -1e16]
        total = 0.0
        for x in data:                     # naive left-to-right accumulation
            total += x
        assert total == 0.0                # 1e16 + 1.0 rounds back to 1e16: the 1.0 is lost
        assert np.array(data).sum() == 0.0  # NumPy's pairwise sum is not compensated either
        assert math.fsum(data) == 1.0      # exactly-rounded summation keeps it
        # (Python >= 3.12 built-in sum() of floats is compensated, so it also gives 1.0.)

    def test_float32_accumulates_more_error_than_float64(self):
        x32 = np.full(1_000_000, 0.1, dtype=np.float32)
        x64 = np.full(1_000_000, 0.1, dtype=np.float64)
        err32 = abs(float(x32.sum(dtype=np.float32)) - 100_000)
        err64 = abs(float(x64.sum()) - 100_000)
        assert err64 < err32

    def test_nan_semantics(self):
        assert np.nan != np.nan
        assert math.isnan(np.mean([1.0, np.nan]))      # NaN propagates
        assert np.nanmean([1.0, np.nan]) == 1.0

    def test_integer_dtype_cannot_hold_nan(self):
        with pytest.raises(ValueError):
            int(np.nan)
        # Casting NaN to int64 does not raise - it warns and yields garbage,
        # which is why missing values are kept in float64 arrays.
        with pytest.warns(RuntimeWarning, match="invalid value"):
            np.array([1.0, np.nan]).astype(np.int64)
