"""Offline unit tests for exact-rational triangle-mesh UV injectivity audit."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from vesuvius.models.evaluation import uv_injectivity as uv_inj_mod
from vesuvius.models.evaluation.uv_injectivity import (
    UVInjectivityError,
    tifxyz_grid_to_triangles,
    uv_injectivity,
)


def test_clean_injective_chart():
    uv = np.array(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    res = uv_injectivity(faces, uv, area_tol=0.0, max_listed_pairs=10)
    assert res.available is True
    assert res.n_triangles == 2
    assert res.n_flipped == 0
    assert res.n_degenerate == 0
    assert res.n_nonadjacent_overlapping_pairs == 0
    assert res.n_adjacent_overlapping_pairs == 0
    assert res.overlap_area_fraction == 0.0
    assert res.total_uv_area == 1.0
    assert res.overlap_area_total == 0.0
    assert res.overlapping_pairs == ()
    assert res.adjacent_overlapping_pairs == ()
    d = res.as_dict()
    assert d["overlapping_pairs"] == []
    assert d["adjacent_overlapping_pairs"] == []


def test_flipped_faces_detected_without_false_overlap():
    uv = np.array(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64
    )
    # Both CW-oriented, sharing diagonal without interior overlap.
    faces = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64)
    res = uv_injectivity(faces, uv)
    assert res.available is True
    assert res.n_triangles == 2
    assert res.n_flipped == 2
    assert res.n_degenerate == 0
    assert res.n_nonadjacent_overlapping_pairs == 0
    assert res.n_adjacent_overlapping_pairs == 0
    assert res.overlap_area_fraction == 0.0
    assert res.total_uv_area == 1.0


def test_near_collinear_ieee754_cancellation_caught_by_exact_fraction():
    eps = 2.0**-52
    # Exact det = (1 + eps)*(1 - eps) - 1 = -2**-104 < 0 (CW / flipped),
    # while IEEE-754 float64 evaluates detl - detr == 0.0.
    uv_cw = np.array(
        [[0.0, 0.0], [1.0 + eps, 1.0], [1.0, 1.0 - eps]], dtype=np.float64
    )
    naive_cw = (uv_cw[1, 0] - uv_cw[0, 0]) * (uv_cw[2, 1] - uv_cw[0, 1]) - (
        uv_cw[1, 1] - uv_cw[0, 1]
    ) * (uv_cw[2, 0] - uv_cw[0, 0])
    assert naive_cw == 0.0

    faces = np.array([[0, 1, 2]], dtype=np.int64)
    res_cw = uv_injectivity(faces, uv_cw)
    assert res_cw.n_flipped == 1
    assert res_cw.n_degenerate == 0

    # Exact det = (1 + eps)^2 - (1 + 2*eps) = +2**-104 > 0 (CCW),
    # while IEEE-754 float64 evaluates detl - detr == 0.0.
    uv_ccw = np.array(
        [[0.0, 0.0], [1.0 + eps, 1.0 + 2.0 * eps], [1.0, 1.0 + eps]],
        dtype=np.float64,
    )
    naive_ccw = (uv_ccw[1, 0] - uv_ccw[0, 0]) * (
        uv_ccw[2, 1] - uv_ccw[0, 1]
    ) - (uv_ccw[1, 1] - uv_ccw[0, 1]) * (uv_ccw[2, 0] - uv_ccw[0, 0])
    assert naive_ccw == 0.0

    res_ccw = uv_injectivity(faces, uv_ccw)
    assert res_ccw.n_flipped == 0
    assert res_ccw.n_degenerate == 0

    # Subnormal-scale triangle triggers the _UNDERFLOW_FLOOR fallback cleanly.
    s = 2.0**-600
    uv_tiny = np.array([[0.0, 0.0], [s, 0.0], [0.0, s]], dtype=np.float64)
    res_tiny = uv_injectivity(faces, uv_tiny)
    assert res_tiny.n_flipped == 0
    assert res_tiny.n_degenerate == 0
    assert res_tiny.overlap_area_fraction == 0.0


def test_nonadjacent_global_foldover_and_adjacent_overlap_exact_area():
    # Unit square split into two CCW triangles (area 0.5 each), plus a
    # disjoint-vertex triangle [0,0]-[1,0]-[0,1] overlapping each half with
    # exact area 0.25 (total overlap 0.5 out of total area 1.5 => 1/3).
    uv = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [[0, 1, 2], [0, 2, 3], [4, 5, 6]], dtype=np.int64
    )
    res = uv_injectivity(faces, uv, area_tol=0.0, max_listed_pairs=1)
    assert res.available is True
    assert res.n_flipped == 0
    assert res.n_degenerate == 0
    assert res.n_nonadjacent_overlapping_pairs == 2
    assert res.n_adjacent_overlapping_pairs == 0
    assert res.total_uv_area == pytest.approx(1.5, rel=0.0, abs=0.0)
    assert res.overlap_area_total == pytest.approx(0.5, rel=0.0, abs=0.0)
    assert res.overlap_area_fraction == pytest.approx(1.0 / 3.0)
    # Count reflects all pairs; listed pairs respect max_listed_pairs=1.
    assert len(res.overlapping_pairs) == 1
    assert res.overlapping_pairs == ((0, 2),)
    assert res.as_dict()["overlapping_pairs"] == [[0, 2]]

    # Strict > area_tol semantics: exact 0.25 is filtered at 0.25, kept at 1/5.
    res_eq = uv_injectivity(faces, uv, area_tol=0.25)
    assert res_eq.n_nonadjacent_overlapping_pairs == 0
    assert res_eq.overlap_area_total == 0.0
    res_lt = uv_injectivity(faces, uv, area_tol=Fraction(1, 5))
    assert res_lt.n_nonadjacent_overlapping_pairs == 2

    # Adjacent fold-over pair sharing edge (0, 1) is counted separately.
    uv_adj = np.array(
        [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [1.0, 1.0]], dtype=np.float64
    )
    f_adj = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int64)
    res_adj = uv_injectivity(f_adj, uv_adj)
    assert res_adj.n_adjacent_overlapping_pairs == 1
    assert res_adj.adjacent_overlapping_pairs == ((0, 1),)
    assert res_adj.n_nonadjacent_overlapping_pairs == 0
    assert res_adj.overlap_area_total == 0.0


def test_empty_and_degenerate_inputs():
    empty_res = uv_injectivity(
        np.zeros((0, 3), dtype=np.int64),
        np.zeros((0, 2), dtype=np.float64),
        area_tol=0,
        max_listed_pairs=10,
    )
    assert empty_res.available is False
    assert empty_res.n_triangles is None
    assert empty_res.as_dict()["available"] is False

    uv_deg = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], dtype=np.float64)
    f_deg = np.array([[0, 1, 2], [0, 0, 1]], dtype=np.int64)
    res_deg = uv_injectivity(
        f_deg, uv_deg, area_tol=Fraction(0), max_listed_pairs=5
    )
    assert res_deg.available is True
    assert res_deg.n_triangles == 2
    assert res_deg.n_degenerate == 2
    assert res_deg.n_flipped == 0
    assert res_deg.total_uv_area == 0.0
    assert res_deg.overlap_area_fraction is None
    assert res_deg.n_nonadjacent_overlapping_pairs == 0
    assert res_deg.n_adjacent_overlapping_pairs == 0


def test_broad_phase_grid_matches_brute_force():
    rng = np.random.default_rng(123)
    uv_many = rng.uniform(0.0, 1.0, size=(60, 2))
    faces_many = np.arange(54, dtype=np.int64).reshape(18, 3)
    np.testing.assert_array_equal(
        uv_inj_mod._candidate_pairs(faces_many, uv_many, broad_phase="grid"),
        uv_inj_mod._candidate_pairs(faces_many, uv_many, broad_phase="brute"),
    )

    # One large triangle over tiny triangles exercises grid cell-doubling.
    uv_scale = np.vstack(
        [
            rng.uniform(0.0, 0.001, size=(30, 2)),
            np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 100.0]]),
        ]
    )
    faces_scale = np.vstack(
        [
            np.arange(30, dtype=np.int64).reshape(10, 3),
            np.array([[30, 31, 32]], dtype=np.int64),
        ]
    )
    np.testing.assert_array_equal(
        uv_inj_mod._candidate_pairs(faces_scale, uv_scale, broad_phase="grid"),
        uv_inj_mod._candidate_pairs(faces_scale, uv_scale, broad_phase="brute"),
    )

    with pytest.raises(ValueError, match="broad_phase"):
        uv_inj_mod._candidate_pairs(faces_many, uv_many, broad_phase="invalid")


def test_validation_refusals():
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int64)

    with pytest.raises(UVInjectivityError):
        uv_injectivity(np.array([[0.0, 1.0, 2.0]]), uv)
    with pytest.raises(UVInjectivityError):
        uv_injectivity(np.array([[0, 1]]), uv)
    with pytest.raises(UVInjectivityError):
        uv_injectivity(faces, np.zeros((3, 3)))
    with pytest.raises(UVInjectivityError):
        uv_injectivity(faces, np.zeros((3, 2), dtype=np.int64))
    if np.dtype(np.longdouble).itemsize > 8:
        with pytest.raises(UVInjectivityError):
            uv_injectivity(faces, uv.astype(np.longdouble))
        with pytest.raises(UVInjectivityError):
            uv_injectivity(faces, uv, area_tol=np.longdouble(0.1))
    with pytest.raises(UVInjectivityError):
        uv_injectivity(faces, np.array([[np.nan, 0.0]] * 3))
    with pytest.raises(UVInjectivityError):
        uv_injectivity(faces, np.array([[2.0**505, 0.0]] * 3))
    with pytest.raises(UVInjectivityError):
        uv_injectivity(np.array([[0, 1, 99]]), uv)
    with pytest.raises(UVInjectivityError):
        uv_injectivity(faces, uv, area_tol=True)
    with pytest.raises(UVInjectivityError):
        uv_injectivity(faces, uv, area_tol=-0.01)
    with pytest.raises(UVInjectivityError):
        uv_injectivity(faces, uv, area_tol=float("inf"))
    with pytest.raises(UVInjectivityError):
        uv_injectivity(faces, uv, area_tol=10**400)
    with pytest.raises(UVInjectivityError):
        uv_inj_mod._exact_tolerance("bad")
    with pytest.raises(UVInjectivityError):
        uv_injectivity(faces, uv, max_listed_pairs=True)
    with pytest.raises(UVInjectivityError):
        uv_injectivity(faces, uv, max_listed_pairs=-1)


def test_tifxyz_grid_to_triangles_and_injectivity():
    mask = np.array([[True, True, True], [True, True, False]], dtype=bool)
    faces, uv = tifxyz_grid_to_triangles(mask, scale_yx=(0.05, 0.2))
    assert faces.shape == (2, 3)
    assert uv.shape == (4, 2)
    np.testing.assert_allclose(uv.max(axis=0), [1.0 / 0.2, 1.0 / 0.05])
    res = uv_injectivity(faces, uv)
    assert res.available is True
    assert res.n_flipped == 0
    assert res.n_degenerate == 0
    assert res.overlap_area_fraction == 0.0
    assert res.total_uv_area == pytest.approx(100.0)

    # Custom uv_grid with an inverted corner detects flipped & overlapping faces.
    uv_grid = np.zeros((2, 3, 2), dtype=np.float64)
    for r in range(2):
        for c in range(3):
            uv_grid[r, c] = [float(c), float(r)]
    mask_full = np.ones((2, 3), dtype=bool)
    uv_grid[0, 2] = [0.25, 0.5]  # fold right quad into left quad
    f_fold, uv_fold = tifxyz_grid_to_triangles(mask_full, uv_grid=uv_grid)
    res_fold = uv_injectivity(f_fold, uv_fold)
    assert res_fold.n_flipped >= 1
    assert res_fold.n_nonadjacent_overlapping_pairs + res_fold.n_adjacent_overlapping_pairs >= 1

    # Degenerate / too-small masks return empty arrays cleanly.
    f_empty, uv_empty = tifxyz_grid_to_triangles(np.ones((1, 5), dtype=bool))
    assert f_empty.shape == (0, 3)
    assert uv_empty.shape == (0, 2)
    assert uv_injectivity(f_empty, uv_empty).available is False

    f_none, uv_none = tifxyz_grid_to_triangles(np.zeros((4, 4), dtype=bool))
    assert f_none.shape == (0, 3)
    assert uv_none.shape == (0, 2)

    with pytest.raises(UVInjectivityError):
        tifxyz_grid_to_triangles(np.ones((2, 2), dtype=np.int64))
    with pytest.raises(UVInjectivityError):
        tifxyz_grid_to_triangles(mask, scale_yx=(0.0, 1.0))
    with pytest.raises(UVInjectivityError):
        tifxyz_grid_to_triangles(mask, scale_yx=(True, 1.0))
    with pytest.raises(UVInjectivityError):
        tifxyz_grid_to_triangles(mask, uv_grid=np.zeros((2, 2, 2)))
    with pytest.raises(UVInjectivityError):
        tifxyz_grid_to_triangles(mask, uv_grid=np.zeros((2, 3, 2), dtype=np.int64))
