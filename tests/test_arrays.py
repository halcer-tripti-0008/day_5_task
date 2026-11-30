"""Task A - array creation, shapes, dtypes, indexing and filtering."""

import random

import numpy as np
import pytest

from ticket_analytics import (
    NUMERIC_FIELDS,
    describe_array,
    field_to_array,
    filter_by_mask,
    generate_tickets,
    tickets_to_matrix,
)

TICKETS = [
    {"ticket_id": "A", "priority": 1, "resolution_hours": 2.5, "satisfaction": 5},
    {"ticket_id": "B", "priority": 3, "resolution_hours": None, "satisfaction": 4},
    {"ticket_id": "C", "priority": 2, "resolution_hours": 10.0},  # satisfaction key absent
]


class TestFieldToArray:
    def test_shape_and_dtype(self):
        arr = field_to_array(TICKETS, "priority")
        assert arr.shape == (3,)
        assert arr.ndim == 1
        assert arr.dtype == np.float64
        np.testing.assert_array_equal(arr, [1.0, 3.0, 2.0])

    def test_none_becomes_nan(self):
        arr = field_to_array(TICKETS, "resolution_hours")
        assert np.isnan(arr[1])
        np.testing.assert_array_equal(arr[[0, 2]], [2.5, 10.0])

    def test_missing_key_becomes_nan(self):
        arr = field_to_array(TICKETS, "satisfaction")
        np.testing.assert_array_equal(np.isnan(arr), [False, False, True])

    def test_empty_ticket_list(self):
        arr = field_to_array([], "priority")
        assert arr.shape == (0,)
        assert arr.dtype == np.float64

    @pytest.mark.parametrize("bad", ["3", True, [1], {"x": 1}])
    def test_non_numeric_rejected(self, bad):
        with pytest.raises(TypeError, match="must be a real number"):
            field_to_array([{"priority": bad}], "priority")

    def test_numpy_scalars_accepted(self):
        arr = field_to_array([{"x": np.int32(4)}, {"x": np.float32(1.5)}], "x")
        np.testing.assert_array_equal(arr, [4.0, 1.5])


class TestTicketsToMatrix:
    def test_shape_rows_are_tickets_columns_are_fields(self):
        m = tickets_to_matrix(TICKETS, ["priority", "resolution_hours"])
        assert m.shape == (3, 2)
        assert m.dtype == np.float64
        np.testing.assert_array_equal(m[:, 0], [1, 3, 2])   # column = field
        np.testing.assert_array_equal(m[0], [1.0, 2.5])     # row = ticket

    def test_default_fields(self):
        m = tickets_to_matrix(generate_tickets(50))
        assert m.shape == (50, len(NUMERIC_FIELDS))

    def test_empty_tickets_keep_column_count(self):
        m = tickets_to_matrix([], ["priority", "satisfaction"])
        assert m.shape == (0, 2)
        assert m.dtype == np.float64

    def test_no_fields_rejected(self):
        with pytest.raises(ValueError):
            tickets_to_matrix(TICKETS, [])


class TestDescribeAndTransforms:
    def test_describe_array(self):
        info = describe_array(np.zeros((4, 3)))
        assert info == {
            "shape": (4, 3), "ndim": 2, "size": 12, "dtype": "float64",
            "itemsize": 8, "nbytes": 96, "c_contiguous": True,
        }

    def test_transpose_is_a_view_and_not_c_contiguous(self):
        m = np.zeros((4, 3))
        t = m.T
        assert t.shape == (3, 4)
        assert np.shares_memory(m, t)
        assert describe_array(t)["c_contiguous"] is False

    def test_predicted_shapes(self):
        m = tickets_to_matrix(generate_tickets(100))           # (100, 5)
        assert m[:10, 1:3].shape == (10, 2)
        assert m[0].shape == (5,)
        assert m[:, [0]].shape == (100, 1)
        assert m.reshape(-1).shape == (500,)
        assert m.reshape(50, -1).shape == (50, 10)
        assert np.concatenate([m, m], axis=0).shape == (200, 5)
        assert np.concatenate([m, m], axis=1).shape == (100, 10)
        assert np.stack([m, m]).shape == (2, 100, 5)
        assert np.nansum(m, axis=0).shape == (5,)
        assert np.nansum(m, axis=1).shape == (100,)
        assert np.nansum(m, axis=0, keepdims=True).shape == (1, 5)

    def test_reshape_incompatible_size_raises(self):
        with pytest.raises(ValueError):
            np.zeros((100, 5)).reshape(3, -1)


class TestFilterByMask:
    def test_filter_1d(self):
        arr = np.array([1.0, 5.0, 3.0])
        np.testing.assert_array_equal(filter_by_mask(arr, arr > 2), [5.0, 3.0])

    def test_filter_rows_of_matrix(self):
        m = tickets_to_matrix(TICKETS, ["priority", "resolution_hours"])
        out = filter_by_mask(m, m[:, 0] <= 2)
        assert out.shape == (2, 2)
        np.testing.assert_array_equal(out[:, 0], [1, 2])

    def test_filter_matches_list_comprehension(self):
        tickets = generate_tickets(500, seed=1)
        m = tickets_to_matrix(tickets, ["priority", "first_response_minutes"])
        vec = filter_by_mask(m, m[:, 0] == 1)[:, 1]
        ref = [t["first_response_minutes"] for t in tickets if t["priority"] == 1]
        np.testing.assert_array_equal(vec, ref)

    def test_empty_result_keeps_columns(self):
        m = np.ones((3, 2))
        assert filter_by_mask(m, np.zeros(3, dtype=bool)).shape == (0, 2)

    def test_integer_mask_rejected(self):
        # [1, 0, 1] as fancy indexing would return rows 1, 0, 1 - silently wrong.
        with pytest.raises(TypeError, match="dtype bool"):
            filter_by_mask(np.arange(3.0), np.array([1, 0, 1]))

    @pytest.mark.parametrize("mask", [np.ones(2, bool), np.ones(4, bool),
                                      np.ones((3, 2), bool), np.array(True)])
    def test_wrong_mask_shape_rejected(self, mask):
        with pytest.raises(ValueError, match="does not match"):
            filter_by_mask(np.arange(3.0), mask)


class TestGenerateTickets:
    def test_reproducible_with_seed(self):
        assert generate_tickets(200, seed=7) == generate_tickets(200, seed=7)

    def test_different_seed_differs(self):
        assert generate_tickets(200, seed=7) != generate_tickets(200, seed=8)

    def test_does_not_touch_global_random_state(self):
        random.seed(0)
        expected = random.random()
        random.seed(0)
        generate_tickets(100)
        assert random.random() == expected

    def test_value_ranges(self):
        m = tickets_to_matrix(generate_tickets(2000))
        prio, frt, res, reopen, csat = m.T
        assert set(np.unique(prio)) <= {1, 2, 3, 4}
        assert (frt > 0).all()
        assert np.isnan(res).any() and (res[~np.isnan(res)] > 0).all()
        assert (reopen >= 0).all()
        valid_csat = csat[~np.isnan(csat)]
        assert ((valid_csat >= 1) & (valid_csat <= 5)).all()

    def test_zero_and_negative(self):
        assert generate_tickets(0) == []
        with pytest.raises(ValueError):
            generate_tickets(-1)
