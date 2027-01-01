"""Offline synthetic tests for vesuvius.structure_tensor.field_operators."""

from __future__ import annotations

import numpy as np
import pytest

from vesuvius.structure_tensor import field_operators
from vesuvius.structure_tensor.field_operators import (
    coherence_maps,
    parabolic_valley_refinement_fused,
    slope_field,
)


def test_public_exports():
    assert field_operators.__all__ == [
        "parabolic_valley_refinement_fused",
        "coherence_maps",
        "slope_field",
    ]


# ---------------------------------------------------------------------------
# parabolic_valley_refinement_fused
# ---------------------------------------------------------------------------


def test_parabolic_valley_subvoxel_center_and_depth_1d():
    x = np.arange(8, dtype=np.float64)
    for true_center in (2.6, 3.0, 3.25, 4.49):
        signal = (x - true_center) ** 2 + 5.0
        has_cross, offset, depth = parabolic_valley_refinement_fused(signal)
        assert has_cross.shape == (7,)
        assert has_cross.dtype == np.bool_
        assert offset.dtype == np.float64
        assert depth.dtype == np.float64

        marked = np.flatnonzero(has_cross)
        assert len(marked) == 1
        idx = int(marked[0])
        np.testing.assert_allclose(idx + offset[idx], true_center, atol=1e-12)
        expected_depth = 0.5 * (signal[idx - 1] + signal[idx + 1]) - 5.0
        np.testing.assert_allclose(depth[idx], expected_depth, atol=1e-12)
        assert np.all(offset[~has_cross] == 0.0)
        assert np.all(depth[~has_cross] == 0.0)


def test_parabolic_valley_3d_inter_sheet_recovery_and_flat_minimum():
    # Layered 3-D volume with sub-voxel inter-sheet intensity minima along axis 0
    z = np.arange(16, dtype=np.float64)[:, None, None]
    y = np.zeros((1, 4, 5), dtype=np.float64)
    # Cosine sheets: minima at z = 3.3, 9.3 (period 6.0)
    vol = 100.0 + 40.0 * np.cos(2.0 * np.pi * (z - 0.3) / 6.0) + y
    has_cross, offset, depth = parabolic_valley_refinement_fused(vol, vol.shape)

    n0 = (vol.shape[0] - 1) * vol.shape[1] * vol.shape[2]
    n1 = vol.shape[0] * (vol.shape[1] - 1) * vol.shape[2]
    n2 = vol.shape[0] * vol.shape[1] * (vol.shape[2] - 1)
    assert has_cross.shape == (n0 + n1 + n2,)

    # Axis-0 edges contain both sheet-gap minima; axes 1 and 2 are constant
    axis0_cross = has_cross[:n0].reshape(vol.shape[0] - 1, vol.shape[1], vol.shape[2])
    axis0_off = offset[:n0].reshape(vol.shape[0] - 1, vol.shape[1], vol.shape[2])
    axis0_dep = depth[:n0].reshape(vol.shape[0] - 1, vol.shape[1], vol.shape[2])
    assert not np.any(has_cross[n0:])

    assert np.all(axis0_cross[3, :, :])
    assert np.all(axis0_cross[9, :, :])
    assert int(axis0_cross.sum()) == 2 * vol.shape[1] * vol.shape[2]
    np.testing.assert_allclose(3.0 + axis0_off[3], 3.3, atol=0.05)
    np.testing.assert_allclose(9.0 + axis0_off[9], 9.3, atol=0.05)
    assert np.all(axis0_dep[3] > 10.0)
    assert np.all(axis0_dep[9] > 10.0)

    # Flat-bottomed minimum: v = [3, 1, 1, 4] marks edge (1, 2) with offset clamped in [-0.5, 0.5]
    flat = np.array([3.0, 1.0, 1.0, 4.0], dtype=np.float64)
    hc_flat, off_flat, dep_flat = parabolic_valley_refinement_fused(flat, (4,))
    assert hc_flat.tolist() == [False, True, False]
    assert -0.5 <= off_flat[1] <= 0.5
    assert dep_flat[1] > 0.0


def test_parabolic_valley_uint8_subnormal_degenerate_and_validation():
    u8 = np.array([200, 50, 150, 220], dtype=np.uint8)
    hc, off, dep = parabolic_valley_refinement_fused(u8)
    assert hc.tolist() == [False, True, False]
    assert -0.5 <= off[1] <= 0.5
    assert dep[1] > 0.0

    subnormal = (2.0**-1000) * np.array([4.0, 1.0, 3.0, 5.0], dtype=np.float64)
    hc_s, off_s, dep_s = parabolic_valley_refinement_fused(subnormal, (4,))
    assert hc_s.tolist() == [False, True, False]
    assert -0.5 <= off_s[1] <= 0.5
    assert dep_s[1] > 0.0

    deg = np.array([[3.0, 1.0, 2.0]], dtype=np.float64)
    hc_d, _, _ = parabolic_valley_refinement_fused(deg, (1, 3))
    assert hc_d.tolist() == [False, True]

    hc_tiny, off_tiny, dep_tiny = parabolic_valley_refinement_fused(np.ones((1, 2)))
    assert hc_tiny.tolist() == [False]
    assert off_tiny.tolist() == [0.0]
    assert dep_tiny.tolist() == [0.0]

    with pytest.raises(ValueError, match="NaN/Inf"):
        parabolic_valley_refinement_fused(np.array([1.0, np.nan, 2.0]), (3,))
    with pytest.raises(ValueError, match="NaN/Inf"):
        parabolic_valley_refinement_fused(np.array([1.0, np.inf, 2.0]))
    with pytest.raises(ValueError, match="grid_shape"):
        parabolic_valley_refinement_fused(np.zeros((3, 3)), (3, 4))
    with pytest.raises(ValueError, match="positive"):
        parabolic_valley_refinement_fused(np.zeros((0, 3)), (0, 3))
    with pytest.raises(ValueError, match="positive"):
        parabolic_valley_refinement_fused(np.array(1.0), ())


# ---------------------------------------------------------------------------
# coherence_maps
# ---------------------------------------------------------------------------


def test_coherence_maps_amplitude_invariance_sheets_vs_noise():
    r = np.arange(40, dtype=np.float64)[:, None]
    sheets = np.broadcast_to(np.sin(2.0 * np.pi * r / 8.0), (40, 48)).copy()

    base = coherence_maps(sheets, j_traces=5, k_samples=9)
    scaled_up = coherence_maps(7.5 * sheets, j_traces=5, k_samples=9)
    scaled_down = coherence_maps(1e-4 * sheets, j_traces=5, k_samples=9)

    assert set(base.keys()) == {"ratio", "lam_max", "raw"}
    np.testing.assert_allclose(base["ratio"], 1.0, atol=1e-9)
    np.testing.assert_allclose(base["ratio"], scaled_up["ratio"], atol=1e-9)
    np.testing.assert_allclose(base["ratio"], scaled_down["ratio"], atol=1e-9)
    np.testing.assert_allclose(scaled_up["lam_max"], (7.5**2) * base["lam_max"], rtol=1e-9)
    np.testing.assert_allclose(base["raw"], np.abs(sheets))

    # Incoherent white noise yields substantially lower C3 ratio than layered sheets
    rng = np.random.default_rng(123)
    noise = rng.standard_normal(sheets.shape)
    noise_maps = coherence_maps(noise, j_traces=5, k_samples=9)
    assert float(np.median(base["ratio"])) > 0.99
    assert float(np.median(noise_maps["ratio"])) < 0.55
    assert np.all((noise_maps["ratio"] >= 0.0) & (noise_maps["ratio"] <= 1.0 + 1e-12))

    # Quarter-cycle phase tear drops coherence sharply at the seam
    torn = sheets.copy()
    torn[:, 24:] = np.cos(2.0 * np.pi * r / 8.0)
    torn_maps = coherence_maps(torn, j_traces=5, k_samples=9)
    assert float(torn_maps["ratio"][20, 24]) < 0.7
    assert float(torn_maps["ratio"][20, 12]) > 0.99

    # Constant input avoids division by zero
    flat = coherence_maps(np.full((12, 12), 42.0), j_traces=3, k_samples=5)
    np.testing.assert_allclose(flat["ratio"], 0.0, atol=1e-15)
    np.testing.assert_allclose(flat["lam_max"], 0.0, atol=1e-15)


def test_coherence_maps_validation_errors():
    with pytest.raises(ValueError, match="2-D"):
        coherence_maps(np.zeros((4, 4, 4)))
    with pytest.raises(ValueError, match="non-empty"):
        coherence_maps(np.zeros((0, 8)))
    with pytest.raises(ValueError, match="NaN/Inf"):
        coherence_maps(np.array([[1.0, np.nan], [2.0, 3.0]]))
    with pytest.raises(ValueError, match="positive"):
        coherence_maps(np.ones((4, 4)), j_traces=0, k_samples=5)
    with pytest.raises(ValueError, match="positive"):
        coherence_maps(np.ones((4, 4)), j_traces=5, k_samples=0)


# ---------------------------------------------------------------------------
# slope_field
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_cycles,wavelength,expected_slope", [(2.0, 16.0, 0.5), (-3.0, 16.0, -0.75), (0.0, 12.0, 0.0)])
def test_slope_field_recovers_dipping_synthetic_layers(n_cycles, wavelength, expected_slope):
    r_n, t_n = 48, 64
    r = np.arange(r_n, dtype=np.float64)[:, None]
    t = np.arange(t_n, dtype=np.float64)[None, :]
    # Periodic in t: P[r, t] = sin(2*pi*(r / wavelength - n_cycles * t / t_n))
    # => slope = (n_cycles / t_n) / (1 / wavelength)
    wave = np.sin(2.0 * np.pi * (r / wavelength - (n_cycles * t) / t_n))

    sigma = slope_field(wave, radius_smooth=2.0, angle_smooth=2.0, n_iter=10, slope_bound=2.0)
    assert sigma.shape == (r_n, t_n)
    assert sigma.dtype == np.float64
    assert np.all(np.isfinite(sigma))
    assert np.all(np.abs(sigma) <= 2.0)
    interior = sigma[8:-8, :]
    np.testing.assert_allclose(np.median(interior), expected_slope, atol=0.05)


def test_slope_field_clip_bound_zero_smoothing_constant_and_errors():
    r_n, t_n = 48, 64
    r = np.arange(r_n, dtype=np.float64)[:, None]
    t = np.arange(t_n, dtype=np.float64)[None, :]
    steep = np.sin(2.0 * np.pi * (r / 16.0 - (6.0 * t) / t_n))  # true slope = 1.5
    clipped = slope_field(steep, slope_bound=0.5, n_iter=6)
    assert np.all(np.abs(clipped) <= 0.5)
    np.testing.assert_allclose(np.median(clipped[8:-8, :]), 0.5, atol=1e-6)

    flat = slope_field(np.ones((16, 16)), n_iter=2, slope_bound=1.5)
    np.testing.assert_allclose(flat, 0.0, atol=1e-12)

    # Zero smoothing on either or both axes runs cleanly
    wave = np.sin(2.0 * np.pi * (r / 16.0 - (2.0 * t) / t_n))
    unsmoothed = slope_field(wave, radius_smooth=0.0, angle_smooth=0.0, n_iter=4, slope_bound=2.0)
    assert np.all(np.isfinite(unsmoothed))
    assert np.all(np.abs(unsmoothed) <= 2.0)

    with pytest.raises(ValueError, match="2-D"):
        slope_field(np.zeros((4, 4, 4)))
    with pytest.raises(ValueError, match="non-empty"):
        slope_field(np.zeros((4, 0)))
    with pytest.raises(ValueError, match="NaN/Inf"):
        slope_field(np.array([[1.0, np.inf], [0.0, 1.0]]))
    with pytest.raises(ValueError, match="non-negative"):
        slope_field(np.zeros((8, 8)), radius_smooth=-1.0)
    with pytest.raises(ValueError, match="non-negative"):
        slope_field(np.zeros((8, 8)), n_iter=-1)
    with pytest.raises(ValueError, match="non-negative"):
        slope_field(np.zeros((8, 8)), slope_bound=-0.1)
