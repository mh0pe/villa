"""Offline unit tests for local 72^3 sub-voxel TIFXYZ surface transfer."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
from scipy.ndimage import gaussian_filter, map_coordinates, shift as nd_shift
import tifffile

from vesuvius.tifxyz_label_transfer import transfer_surface as ts


def _make_textured_volume(
    shape: tuple[int, int, int],
    *,
    seed: int = 7,
    sigma: float = 2.0,
) -> np.ndarray:
    """Create a smooth, high-contrast uint8 3D volume resembling CT fiber texture."""
    rng = np.random.default_rng(seed)
    field = rng.standard_normal(shape).astype(np.float32)
    smooth = gaussian_filter(field, sigma=sigma)
    # Add directional layering so least-squares and phase correlation lock sharply.
    zz = np.arange(shape[0], dtype=np.float32)[:, None, None]
    yy = np.arange(shape[1], dtype=np.float32)[None, :, None]
    xx = np.arange(shape[2], dtype=np.float32)[None, None, :]
    layers = (
        0.5 * np.sin(2.0 * np.pi * yy / 17.0 + 0.15 * zz)
        + 0.4 * np.cos(2.0 * np.pi * xx / 23.0 + 0.10 * zz)
        + 0.3 * np.sin(2.0 * np.pi * zz / 19.0)
    )
    combined = smooth / (float(smooth.std()) + 1e-6) + 0.6 * layers
    scaled = 128.0 + 42.0 * combined
    return np.clip(np.rint(scaled), 10, 245).astype(np.uint8)


def _warp_volume(
    volume: np.ndarray,
    shift_fn,
) -> np.ndarray:
    """Synthesize ``new`` such that ``new(p + shift_fn(p)) ~= old(p)``."""
    zz, yy, xx = np.meshgrid(
        np.arange(volume.shape[0], dtype=np.float64),
        np.arange(volume.shape[1], dtype=np.float64),
        np.arange(volume.shape[2], dtype=np.float64),
        indexing="ij",
    )
    coords_new = np.stack([zz, yy, xx], axis=-1)
    # Fixed-point iteration solves p_old + s(p_old) = p_new for inverse pullback.
    s = shift_fn(coords_new)
    for _ in range(3):
        s = shift_fn(coords_new - s)
    src = [zz - s[..., 0], yy - s[..., 1], xx - s[..., 2]]
    warped = map_coordinates(
        volume.astype(np.float32), src, order=3, mode="constant", cval=0.0
    )
    return np.clip(np.rint(warped), 0, 255).astype(np.uint8)


def _write_zarr_v2_uint8(path: Path, array: np.ndarray, chunk_size: int = 64) -> None:
    lvl = path / "0"
    lvl.mkdir(parents=True, exist_ok=True)
    meta = {
        "zarr_format": 2,
        "shape": [int(v) for v in array.shape],
        "chunks": [chunk_size, chunk_size, chunk_size],
        "dtype": "|u1",
        "compressor": None,
        "dimension_separator": ".",
        "fill_value": 0,
        "order": "C",
    }
    (lvl / ".zarray").write_text(json.dumps(meta), encoding="utf-8")
    (path / ".zgroup").write_text(json.dumps({"zarr_format": 2}), encoding="utf-8")
    nz, ny, nx = (int(np.ceil(s / chunk_size)) for s in array.shape)
    for kz in range(nz):
        for ky in range(ny):
            for kx in range(nx):
                buf = np.zeros((chunk_size, chunk_size, chunk_size), dtype=np.uint8)
                sl_src = (
                    slice(kz * chunk_size, min((kz + 1) * chunk_size, array.shape[0])),
                    slice(ky * chunk_size, min((ky + 1) * chunk_size, array.shape[1])),
                    slice(kx * chunk_size, min((kx + 1) * chunk_size, array.shape[2])),
                )
                sl_dst = tuple(slice(0, s.stop - s.start) for s in sl_src)
                buf[sl_dst] = array[sl_src]
                (lvl / f"{kz}.{ky}.{kx}").write_bytes(buf.tobytes())


def _write_tifxyz(
    folder: Path,
    positions_zyx: np.ndarray,
    *,
    mask: np.ndarray | None = None,
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    ok = np.isfinite(positions_zyx).all(axis=-1)
    for idx, axis in enumerate("zyx"):
        tifffile.imwrite(
            folder / f"{axis}.tif",
            np.where(ok, positions_zyx[..., idx], -1.0).astype(np.float32),
        )
    meta = {
        "format": "tifxyz",
        "scale": [0.05, 0.05],
        "bbox": [
            positions_zyx[ok].min(axis=0)[::-1].tolist(),
            positions_zyx[ok].max(axis=0)[::-1].tolist(),
        ],
    }
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    if mask is not None:
        Image.fromarray(mask.astype(np.uint8)).save(folder / "mask.png")


def _plane_sheet(
    z_val: float,
    y_vals: np.ndarray,
    x_vals: np.ndarray,
) -> np.ndarray:
    yy, xx = np.meshgrid(y_vals, x_vals, indexing="ij")
    zz = np.full_like(yy, z_val, dtype=np.float64)
    return np.stack([zz, yy.astype(np.float64), xx.astype(np.float64)], axis=-1)


def test_coarse_and_fine_least_squares_subvoxel_recovery() -> None:
    old = _make_textured_volume((128, 128, 128), seed=11)
    true_shift = np.array([3.35, -2.72, 1.48], dtype=np.float64)
    new = np.clip(
        np.rint(nd_shift(old.astype(np.float32), true_shift, order=3, mode="nearest")),
        0,
        255,
    ).astype(np.uint8)

    s_coarse, peak = ts.coarse_shift(old, new)
    assert peak > 60.0
    np.testing.assert_array_equal(s_coarse, np.round(true_shift).astype(np.int64))

    old_vol = ts.ArrayVolume(old)
    new_vol = ts.ArrayVolume(new)
    origin = np.array([28, 28, 28], dtype=np.int64)
    s_fine, corr = ts.fine_shift_least_squares(
        old_vol.box(origin, 72), new_vol.box(origin + s_coarse, 72)
    )
    recovered = s_coarse + s_fine
    err = float(np.linalg.norm(recovered - true_shift))
    assert corr > 0.98
    assert err < 0.08, f"least-squares error {err:.4f} vox >= 0.08 (got {recovered})"


def test_fine_phase_correlation_subvoxel_recovery() -> None:
    old = _make_textured_volume((112, 112, 112), seed=13)
    true_shift = np.array([-2.40, 1.65, -0.35], dtype=np.float64)
    new = np.clip(
        np.rint(nd_shift(old.astype(np.float32), true_shift, order=3, mode="nearest")),
        0,
        255,
    ).astype(np.uint8)

    s_coarse, peak = ts.coarse_shift(old, new)
    assert peak > 60.0

    old_vol = ts.ArrayVolume(old)
    new_vol = ts.ArrayVolume(new)
    origin = np.array([20, 20, 20], dtype=np.int64)
    s_fine, corr = ts.fine_shift_phase_correlation(
        old_vol.box(origin, 72), new_vol.box(origin + s_coarse, 72), upsample=20
    )
    recovered = s_coarse + s_fine
    err = float(np.linalg.norm(recovered - true_shift))
    assert corr > 0.98
    assert err < 0.10, f"phase-correlation error {err:.4f} vox >= 0.10 (got {recovered})"


@pytest.mark.parametrize("method", ["least-squares", "phase-correlation"])
def test_warped_surface_transfer_subvoxel_and_loo_report(method: str) -> None:
    def shift_fn(p: np.ndarray) -> np.ndarray:
        z, y, x = p[..., 0], p[..., 1], p[..., 2]
        dz = 2.4 + 0.004 * (z - 72.0) + 0.003 * (y - 120.0) + 0.25 * np.sin(2.0 * np.pi * x / 800.0)
        dy = -3.1 + 0.003 * (y - 120.0) - 0.002 * (x - 140.0) + 0.20 * np.cos(2.0 * np.pi * y / 700.0)
        dx = 1.7 + 0.003 * (x - 140.0) + 0.15 * np.sin(2.0 * np.pi * (y + x) / 900.0)
        return np.stack([dz, dy, dx], axis=-1)

    old = _make_textured_volume((144, 240, 280), seed=21)
    new = _warp_volume(old, shift_fn)
    sheet = _plane_sheet(
        72.0,
        np.linspace(44.0, 196.0, 9),
        np.linspace(44.0, 236.0, 11),
    )
    sheet[..., 0] = 60.0 + 0.12 * (sheet[..., 1] - 44.0)
    expected = sheet + shift_fn(sheet)

    result = ts.transfer_surface(
        sheet,
        ts.ArrayVolume(old),
        ts.ArrayVolume(new),
        apart=48.0,
        cube=72,
        coarse_box=128,
        coarse_samples=4,
        min_coarse_peak=20.0,
        min_match=0.85,
        method=method,
    )

    assert bool(result.valid_mask.all())
    assert int(result.lost_mask.sum()) == 0
    err = np.linalg.norm(result.moved_zyx - expected, axis=-1)
    assert float(np.median(err)) < 0.15, f"{method} median error {np.median(err):.4f}"
    assert float(np.percentile(err, 90)) < 0.15, (
        f"{method} p90 error {np.percentile(err, 90):.4f}"
    )

    report = result.report
    for key in (
        "cells",
        "voxels_between_cells",
        "cells_without_papyrus_on_the_new_scan",
        "places_measured",
        "places_empty_on_the_new_scan",
        "places_used",
        "places_left_out_for_the_check",
        "left_out_error_voxels",
        "moved_by_voxels",
    ):
        assert key in report, f"missing report key: {key}"
    assert report["cells"] == sheet.shape[0] * sheet.shape[1]
    assert report["cells_without_papyrus_on_the_new_scan"] == 0
    assert report["places_left_out_for_the_check"] >= 1
    assert report["left_out_error_voxels"]["middle"] < 0.15
    assert report["left_out_error_voxels"]["ninety_in_100"] < 0.30
    assert "middle" in report["moved_by_voxels"]
    assert "least" in report["moved_by_voxels"]
    assert "most" in report["moved_by_voxels"]
    assert report["moved_by_voxels"]["middle"] > 3.5


def test_missing_papyrus_200_voxel_guard_and_mask_zeroing(tmp_path: Path) -> None:
    old = _make_textured_volume((120, 140, 620), seed=31)
    true_shift = np.array([2.2, -1.3, 1.4], dtype=np.float64)
    new = np.clip(
        np.rint(nd_shift(old.astype(np.float32), true_shift, order=3, mode="nearest")),
        0,
        255,
    ).astype(np.uint8)
    # Remove papyrus on the right half so vertices past x=380 exceed 200 vox from x<=180.
    new[:, :, 220:] = 0

    sheet = _plane_sheet(
        60.0,
        np.linspace(40.0, 100.0, 4),
        np.linspace(40.0, 560.0, 27),
    )
    src_mask = np.full(sheet.shape[:2], 255, dtype=np.uint8)
    src_mask[0, 0] = 0  # Pre-existing masked cell must remain 0.

    src_dir = tmp_path / "src.tifxyz"
    out_dir = tmp_path / "moved.tifxyz"
    _write_tifxyz(src_dir, sheet, mask=src_mask)

    positions, meta, loaded_mask = ts.load_tifxyz(src_dir)
    assert np.isnan(positions[0, 0, 0])

    result = ts.transfer_surface(
        positions,
        ts.ArrayVolume(old),
        ts.ArrayVolume(new),
        apart=40.0,
        cube=72,
        initial_shift=np.round(true_shift).astype(int),
        max_missing_distance=200.0,
        min_places=4,
    )
    assert result.lost_mask.any(), "expected cells beyond 200 vox to be masked"
    assert result.valid_mask.any(), "expected cells near papyrus to survive"
    assert np.all(np.isnan(result.moved_zyx[result.lost_mask]))
    assert np.all(~result.valid_mask[result.lost_mask])
    assert result.report["cells_without_papyrus_on_the_new_scan"] == int(
        result.lost_mask.sum()
    )
    assert result.report["places_empty_on_the_new_scan"] > 0

    # Far-right column (x=560) must be masked; left column (x=60) must survive.
    assert bool(result.lost_mask[1, -1])
    assert bool(result.valid_mask[1, 1])

    ts.save_tifxyz(out_dir, result.moved_zyx, meta, mask=loaded_mask, source_folder=src_dir)
    saved_mask = np.array(Image.open(out_dir / "mask.png"))
    assert saved_mask[0, 0] == 0
    assert saved_mask[1, -1] == 0
    assert saved_mask[1, 1] == 255
    assert tifffile.imread(out_dir / "x.tif")[1, -1] == -1.0
    assert tifffile.imread(out_dir / "y.tif")[1, -1] == -1.0
    assert tifffile.imread(out_dir / "z.tif")[1, -1] == -1.0
    out_meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert len(out_meta["bbox"]) == 2
    assert len(out_meta["bbox"][0]) == 3


def test_outlier_filter_drops_corrupted_sites() -> None:
    rng = np.random.default_rng(5)
    grid_y, grid_x = np.meshgrid(np.linspace(0, 400, 5), np.linspace(0, 400, 5))
    places = np.column_stack(
        [np.full(grid_y.size, 50.0), grid_y.ravel(), grid_x.ravel()]
    )
    shifts = np.column_stack(
        [
            2.0 + 0.002 * places[:, 1],
            -1.0 + 0.001 * places[:, 2],
            0.5 + 0.0 * places[:, 0],
        ]
    )
    shifts += rng.normal(0.0, 0.03, size=shifts.shape)
    corrupted = [3, 17]
    shifts[corrupted] += np.array([[9.0, -7.0, 5.0], [-8.0, 6.0, -4.0]])

    kept_p, kept_s, kept_idx, dropped = ts.filter_local_outliers(
        places, shifts, width=130.0, passes=2
    )
    assert dropped >= 2
    assert 3 not in kept_idx.tolist()
    assert 17 not in kept_idx.tolist()
    assert len(kept_p) == len(kept_s) == len(kept_idx)


def test_bare_relative_zarr_v2_and_cli_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = _make_textured_volume((112, 192, 192), seed=41)
    true_shift = np.array([1.25, -0.75, 2.30], dtype=np.float64)
    new = np.clip(
        np.rint(nd_shift(old.astype(np.float32), true_shift, order=3, mode="nearest")),
        0,
        255,
    ).astype(np.uint8)

    _write_zarr_v2_uint8(tmp_path / "old_rel.zarr", old, chunk_size=64)
    _write_zarr_v2_uint8(tmp_path / "new_rel.zarr", new, chunk_size=64)
    sheet = _plane_sheet(
        56.0,
        np.linspace(40.0, 152.0, 6),
        np.linspace(40.0, 152.0, 6),
    )
    mask = np.full(sheet.shape[:2], 255, dtype=np.uint8)
    _write_tifxyz(tmp_path / "sheet_in", sheet, mask=mask)

    monkeypatch.chdir(tmp_path)
    scan = ts.ScanVolume("old_rel.zarr", level=0)
    np.testing.assert_array_equal(scan.box((0, 0, 0), old.shape), old)

    exit_code = ts.main(
        [
            "sheet_in",
            "--old",
            "old_rel.zarr",
            "--new",
            "new_rel.zarr",
            "--out",
            "sheet_out",
            "--processes",
            "1",
            "--apart",
            "36",
            "--coarse_box",
            "96",
            "--initial_shift",
            "1",
            "-1",
            "2",
            "--min_places",
            "6",
        ]
    )
    assert exit_code == 0
    report = json.loads((tmp_path / "sheet_out" / "report.json").read_text(encoding="utf-8"))
    assert report["sheet"] == "sheet_in"
    assert report["old"] == "old_rel.zarr"
    assert report["new"] == "new_rel.zarr"
    assert report["left_out_error_voxels"]["ninety_in_100"] < 0.15
    assert (tmp_path / "sheet_out" / "mask.png").exists()
    assert (tmp_path / "sheet_out" / "x.tif").exists()
    assert (tmp_path / "sheet_out" / "y.tif").exists()
    assert (tmp_path / "sheet_out" / "z.tif").exists()


def test_standalone_import_without_optional_dependencies() -> None:
    script = """
import builtins
real_import = builtins.__import__
blocked = {"vc_reader", "skimage", "torch", "napari", "qtpy", "zarr"}
def guarded(name, *args, **kwargs):
    if name.split(".", 1)[0] in blocked:
        raise ModuleNotFoundError(f"blocked optional dep: {name}")
    return real_import(name, *args, **kwargs)
builtins.__import__ = guarded
import importlib.util, pathlib
path = pathlib.Path("vesuvius/src/vesuvius/tifxyz_label_transfer/transfer_surface.py")
spec = importlib.util.spec_from_file_location("transfer_surface", path)
mod = importlib.util.module_from_spec(spec)
import sys
sys.modules["transfer_surface"] = mod
spec.loader.exec_module(mod)
try:
    mod.main(["-h"])
except SystemExit as exc:
    raise SystemExit(exc.code)
"""
    repo_root = Path(__file__).resolve().parents[3]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "usage:" in proc.stdout
    assert "--min-match" in proc.stdout


def test_edge_cases_and_surface_interop() -> None:
    @dataclass
    class DummySurface:
        x: np.ndarray
        y: np.ndarray
        z: np.ndarray
        valid: np.ndarray

    arr = np.full((3, 3), 20.0, dtype=np.float32)
    valid = np.ones((3, 3), dtype=bool)
    valid[1, 2] = False
    pos = ts.positions_from_surface(DummySurface(x=arr, y=arr, z=arr, valid=valid))
    assert np.isnan(pos[1, 2, 0])
    assert pos[0, 0, 0] == 20.0

    zeros = np.zeros((32, 32, 32), dtype=np.uint8)
    assert ts.coarse_shift(zeros, zeros)[1] == 0.0
    assert ts.fine_shift_least_squares(zeros, zeros)[1] == 0.0
    assert ts.fine_shift_phase_correlation(zeros, zeros)[1] == 0.0

    vol = ts.ArrayVolume(np.arange(8, dtype=np.uint8).reshape(2, 2, 2))
    padded = vol.box((-1, -1, -1), 3)
    assert padded.shape == (3, 3, 3)
    assert padded[0, 0, 0] == 0
    assert padded[1, 1, 1] == 0
    assert padded[2, 2, 2] == 7

    with pytest.raises(ValueError, match="coarse box matches"):
        ts.estimate_initial_shift(
            np.zeros((2, 3)), np.array([[0, 0, 0, 10.0], [0, 0, 0, 12.0]])
        )
    with pytest.raises(ValueError, match="unknown fine shift method"):
        ts.estimate_fine_shift(zeros, zeros, method="bogus")
    with pytest.raises(ValueError, match="loo_stride"):
        ts.transfer_surface(
            _plane_sheet(10.0, np.arange(20.0, 40.0, 10.0), np.arange(20.0, 40.0, 10.0)),
            vol,
            vol,
            loo_stride=1,
        )
