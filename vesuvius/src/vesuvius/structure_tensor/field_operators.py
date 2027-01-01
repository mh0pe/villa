"""Pure-NumPy/SciPy layered-field and valley-edge operators for CT volumes.

Ported from ``vesuvius_core.fields`` in ``mh0pe/vesuvius-accelerators``
(``edge_classifier_fused.py``, ``coherence.py``, and ``pwd.py``) with zero
PyTorch or GPU dependencies:

- :func:`parabolic_valley_refinement_fused`: single-pass IEEE-754 ``float64``
  N-D scanline intensity-valley crossing-edge classification with 3-point
  sub-voxel parabolic offset and depth refinement.
- :func:`coherence_maps`: amplitude-invariant Gersztenkorn-Marfurt (1999) C3
  eigenstructure lateral trace coherence (``ratio``, ``lam_max``, ``raw``).
- :func:`slope_field`: Fomel (2010) plane-wave destruction (PWD) local
  layer-slope estimation via Gauss-Newton refinement with separable Gaussian
  shaping regularization.

References
----------
- Gersztenkorn, A. & Marfurt, K. J. (1999), "Eigenstructure-based coherence
  computations as an aid to 3-D structural and stratigraphic mapping",
  *Geophysics* 64(5):1468-1479.
- Fomel, S. (2010), "Predictive painting of 3D seismic volumes",
  *Geophysics* 75(3):A25-A30.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

__all__ = [
    "parabolic_valley_refinement_fused",
    "coherence_maps",
    "slope_field",
]


def _axis_slice(ndim: int, axis: int, lo: int, hi: int) -> tuple[slice, ...]:
    slices = [slice(None)] * ndim
    slices[axis] = slice(lo, hi)
    return tuple(slices)


def _validate_volume(
    volume: np.ndarray,
    grid_shape: tuple[int, ...] | None,
    caller: str,
) -> np.ndarray:
    volume_arr = np.asarray(volume)
    shape_tuple = tuple(volume_arr.shape) if grid_shape is None else tuple(grid_shape)
    if len(shape_tuple) == 0 or any(dim < 1 for dim in shape_tuple):
        raise ValueError(
            f"{caller} requires non-empty positive grid_shape dimensions, got {shape_tuple!r}"
        )
    if tuple(volume_arr.shape) != shape_tuple:
        raise ValueError(f"volume shape {volume_arr.shape!r} != grid_shape {shape_tuple!r}")
    if not np.all(np.isfinite(volume_arr)):
        raise ValueError(
            f"{caller} refuses a volume containing NaN/Inf: non-finite inputs "
            "must not produce fabricated field estimates"
        )
    return volume_arr.astype(np.float64, copy=False)


def _validate_gather(polar: np.ndarray, caller: str) -> np.ndarray:
    polar_arr = np.asarray(polar, dtype=np.float64)
    if polar_arr.ndim != 2:
        raise ValueError(f"{caller} expects a 2-D array, got shape {polar_arr.shape!r}")
    if polar_arr.shape[0] < 1 or polar_arr.shape[1] < 1:
        raise ValueError(
            f"{caller} requires non-empty 2-D dimensions, got shape {polar_arr.shape!r}"
        )
    if not np.all(np.isfinite(polar_arr)):
        raise ValueError(f"{caller} refuses an array containing NaN/Inf")
    return polar_arr


def parabolic_valley_refinement_fused(
    volume: np.ndarray,
    grid_shape: tuple[int, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classify local-minimum crossing edges and refine sub-voxel valley offset and depth.

    Classifies adjacent voxel-pair edges ``(i, i + 1)`` along each coordinate
    axis in ascending axis-major C-order when the 1-D scanline descends into a
    local minimum at ``i`` (``v[i] - v[i - 1] < 0``) and ascends or stays flat
    across ``(i, i + 1)`` (``v[i + 1] - v[i] >= 0``). A 3-point parabola through
    ``(v[i - 1], v[i], v[i + 1])`` is fitted in IEEE-754 ``float64`` without
    squaring the flank difference to preserve dynamic range on subnormal inputs.

    Parameters
    ----------
    volume : ndarray
        Finite N-D scalar intensity field (e.g. a 3-D CT subvolume).
    grid_shape : tuple[int, ...], optional
        Expected N-D grid shape (all dimensions ``>= 1``). Defaults to
        ``volume.shape`` when omitted.

    Returns
    -------
    has_cross : 1-D bool ndarray
        Concatenated axis-major crossing flags (``size - 1`` edges per axis).
    subvoxel_offset : 1-D float64 ndarray
        Fitted parabola minimum offset in ``[-0.5, 0.5]`` voxels relative to
        ``i`` at marked edges, ``0.0`` elsewhere.
    parabolic_depth : 1-D float64 ndarray
        Symmetric depth ``0.5 * (v[i - 1] + v[i + 1]) - v_interp_min`` at marked
        edges, ``0.0`` elsewhere.
    """
    v64 = _validate_volume(volume, grid_shape, "parabolic_valley_refinement_fused")
    ndim = v64.ndim

    has_cross_axes: list[np.ndarray] = []
    offset_axes: list[np.ndarray] = []
    depth_axes: list[np.ndarray] = []

    with np.errstate(all="ignore"):
        for axis in range(ndim):
            size = v64.shape[axis]
            if size == 1:
                has_cross_axes.append(np.empty(0, dtype=np.bool_))
                offset_axes.append(np.empty(0, dtype=np.float64))
                depth_axes.append(np.empty(0, dtype=np.float64))
                continue

            f_minus = v64[_axis_slice(ndim, axis, 0, size - 2)]
            f_zero = v64[_axis_slice(ndim, axis, 1, size - 1)]
            f_plus = v64[_axis_slice(ndim, axis, 2, size)]

            d_prev = np.subtract(f_zero, f_minus)
            d_next = np.subtract(f_plus, f_zero)
            valley_at_i = np.less(d_prev, 0.0) & np.greater_equal(d_next, 0.0)

            two_f0 = np.multiply(2.0, f_zero)
            denom = np.add(np.subtract(f_minus, two_f0), f_plus)
            safe_denom = np.where(np.not_equal(denom, 0.0), denom, 1.0)
            flank_difference = np.subtract(f_minus, f_plus)
            offset = np.clip(
                np.true_divide(np.multiply(0.5, flank_difference), safe_denom),
                -0.5,
                0.5,
            )
            correction = np.multiply(np.multiply(0.25, flank_difference), offset)
            f_interp_min = np.subtract(f_zero, correction)
            half_flanks = np.multiply(0.5, np.add(f_minus, f_plus))
            depth = np.subtract(half_flanks, f_interp_min)

            pad = [(0, 0)] * ndim
            pad[axis] = (1, 0)
            has_cross_axes.append(np.pad(valley_at_i, pad, constant_values=False).ravel())
            offset_axes.append(
                np.pad(np.where(valley_at_i, offset, 0.0), pad, constant_values=0.0).ravel()
            )
            depth_axes.append(
                np.pad(np.where(valley_at_i, depth, 0.0), pad, constant_values=0.0).ravel()
            )

    return (
        np.concatenate(has_cross_axes).astype(np.bool_, copy=False),
        np.concatenate(offset_axes).astype(np.float64, copy=False),
        np.concatenate(depth_axes).astype(np.float64, copy=False),
    )


def coherence_maps(
    polar: np.ndarray,
    *,
    j_traces: int = 5,
    k_samples: int = 9,
) -> dict[str, np.ndarray]:
    """Compute Gersztenkorn-Marfurt C3 eigenstructure coherence on a 2-D gather.

    Measures lateral waveform consistency across ``J`` neighboring traces over a
    ``K``-sample radial/depth window via the dominant-eigenvalue-to-trace ratio
    of the local mean-centered ``J x J`` trace covariance matrix.

    Parameters
    ----------
    polar : (R, T) array_like
        Finite 2-D gather with non-periodic sample axis 0 (edge-clamped) and
        periodic trace/angle axis 1 (wrapped).
    j_traces : int, optional
        Window width ``J`` along periodic trace axis 1 (typically odd).
    k_samples : int, optional
        Window height ``K`` along clamped radial/depth axis 0 (typically odd).

    Returns
    -------
    maps : dict[str, ndarray]
        - ``"ratio"``: amplitude-invariant C3 coherence ``lambda_max / trace(C)``
          in ``[0, 1]`` (``0.0`` where trace variance is zero).
        - ``"lam_max"``: unnormalized dominant eigenvalue of the ``J x J``
          mean-centered covariance matrix ``C``.
        - ``"raw"``: elementwise magnitude ``abs(polar)``.
    """
    polar_arr = _validate_gather(polar, "coherence_maps")
    if j_traces < 1 or k_samples < 1:
        raise ValueError(
            f"j_traces and k_samples must be positive integers, got ({j_traces}, {k_samples})"
        )
    r_n, t_n = polar_arr.shape

    j_half = j_traces // 2
    k_half = k_samples // 2

    dt_offsets = np.arange(-j_half, -j_half + j_traces)
    dr_offsets = np.arange(-k_half, -k_half + k_samples)

    r_idx = np.clip(np.arange(r_n)[:, None] + dr_offsets[None, :], 0, r_n - 1)
    t_idx = (np.arange(t_n)[:, None] + dt_offsets[None, :]) % t_n

    m = polar_arr[r_idx[:, None, None, :], t_idx[None, :, :, None]]
    m_centered = m - m.mean(axis=-1, keepdims=True)
    cov = np.einsum("rtjk,rtik->rtji", m_centered, m_centered)

    eigvals = np.linalg.eigvalsh(cov)
    lam_max = eigvals[..., -1]
    trace = np.trace(cov, axis1=-2, axis2=-1)

    ratio = lam_max / (trace + 1e-30)
    raw = np.abs(polar_arr)

    return {"ratio": ratio, "lam_max": lam_max, "raw": raw}


def _local_average(x: np.ndarray, radius_smooth: float, angle_smooth: float) -> np.ndarray:
    """Separable Gaussian shaping-regularization smoother (clamped axis 0, periodic axis 1)."""
    out = x if radius_smooth == 0.0 else gaussian_filter1d(x, sigma=radius_smooth, axis=0, mode="nearest")
    out = out if angle_smooth == 0.0 else gaussian_filter1d(out, sigma=angle_smooth, axis=1, mode="wrap")
    return out


def _central_diff_t(polar: np.ndarray) -> np.ndarray:
    """Central difference along the periodic angle axis (axis 1)."""
    return (np.roll(polar, -1, axis=1) - np.roll(polar, 1, axis=1)) / 2.0


def _central_diff_r(polar: np.ndarray) -> np.ndarray:
    """Central difference along the non-periodic radius axis (axis 0) with edge replication."""
    padded = np.pad(polar, ((1, 1), (0, 0)), mode="edge")
    return (padded[2:, :] - padded[:-2, :]) / 2.0


def slope_field(
    polar: np.ndarray,
    *,
    radius_smooth: float = 2.0,
    angle_smooth: float = 2.0,
    n_iter: int = 8,
    slope_bound: float = 4.0,
) -> np.ndarray:
    """Estimate local layer slope ``sigma[r, t]`` via shaping-regularized PWD.

    Solves the local plane-wave differential equation
    ``dP/dt + sigma * dP/dr = 0`` via Gauss-Newton refinement with separable
    Gaussian shaping regularization (edge-clamped along axis 0, periodic along
    axis 1).

    Parameters
    ----------
    polar : (R, T) array_like
        Finite 2-D field on a polar or trace-gather grid where axis 0 is
        non-periodic radius/depth and axis 1 is periodic angle/trace.
    radius_smooth, angle_smooth : float, optional
        Non-negative Gaussian standard deviations (in samples) along axis 0 and
        axis 1 used in the shaping-regularized normal equations.
    n_iter : int, optional
        Number of Gauss-Newton refinement steps following the initial estimate.
    slope_bound : float, optional
        Symmetric clip bound applied to ``sigma`` after each update.

    Returns
    -------
    sigma : (R, T) float64 ndarray
        Bounded local slope estimate in ``[-slope_bound, +slope_bound]``.
        A plane wave ``P[r, t] = f(r - sigma * t)`` yields ``+sigma``.
    """
    polar_arr = _validate_gather(polar, "slope_field")
    if radius_smooth < 0.0 or angle_smooth < 0.0:
        raise ValueError(
            f"radius_smooth and angle_smooth must be non-negative, got ({radius_smooth}, {angle_smooth})"
        )
    if n_iter < 0:
        raise ValueError(f"n_iter must be non-negative, got {n_iter}")
    if slope_bound < 0.0:
        raise ValueError(f"slope_bound must be non-negative, got {slope_bound}")

    d_t = _central_diff_t(polar_arr)
    d_r = _central_diff_r(polar_arr)

    eps = 1e-12 * float(np.mean(d_r**2)) + 1e-30
    denom = _local_average(d_r * d_r, radius_smooth, angle_smooth) + eps

    sigma = -_local_average(d_t * d_r, radius_smooth, angle_smooth) / denom
    sigma = np.clip(sigma, -slope_bound, slope_bound)

    for _ in range(n_iter):
        res = d_t + sigma * d_r
        delta = -_local_average(res * d_r, radius_smooth, angle_smooth) / denom
        sigma = np.clip(sigma + delta, -slope_bound, slope_bound)

    return sigma
