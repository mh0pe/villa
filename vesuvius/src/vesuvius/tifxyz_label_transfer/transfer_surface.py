#!/usr/bin/env python3
"""Transfer a traced TIFXYZ surface mesh between paired CT reconstructions.

Estimates local 3D sub-voxel displacements in ``72^3``-voxel cubes sampled
along an existing ``tifxyz`` surface between an earlier scan (``--old``) and a
rebuilt reconstruction of the same projection data (``--new``, such as the
December 2026 ``vctomo-pag1000`` volumes).  Each valid surface vertex moves by
a Gaussian-weighted local linear field fitted to neighboring measurements after
two-pass outlier filtering.  Cells farther than ``200`` voxels from every
surviving measurement are set to ``NaN`` (written as ``-1.0`` in ``x/y/z.tif``)
and zeroed in ``mask.png`` / ``valid_mask``.

Coordinate convention:
    Positions and shifts are ordered ``(z, y, x)`` in scan-voxel coordinates.
    A shift ``s`` means ``new(p + s)`` matches ``old(p)``, so transferred
    surface coordinates are ``q = p + s``.  On disk, ``meta.json["bbox"]``
    retains the standard ``tifxyz`` ``[min_xyz, max_xyz]`` axis order.

Provenance:
    Ported from ``mh0pe/marks-between-scans`` (MIT License; companion preprint
    Paper 21, *Local sub-voxel surface transfer across rebuilt CT volumes*).
    Prior work credit: Andreas Hadjinicolaou's HARMOS (``vctomo-align``, MIT)
    addressed surface, label, and point transfer across rebuilt scans prior to
    ``marks-between-scans``; none of its pre-fitted transforms are used here.

Core runtime dependencies are ``numpy``, ``scipy``, ``tifffile``, and
``Pillow``.  ``vc_reader``, ``zarr``, ``numcodecs``, and ``vc_delta3d`` are
imported lazily only when reading matching volume layouts.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import io
import json
from multiprocessing import Pool
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Protocol, Sequence
import urllib.error
import urllib.request

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy.ndimage import gaussian_filter, shift as nd_shift
from scipy.spatial import cKDTree
import tifffile

try:
    from vesuvius.utils.cli import HyphenUnderscoreParser
except Exception:  # pragma: no cover - standalone execution fallback
    HyphenUnderscoreParser = argparse.ArgumentParser  # type: ignore[assignment]


DEFAULT_STORE_URL = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
DEFAULT_CUBE = 72
DEFAULT_COARSE_BOX = 160
DEFAULT_COARSE_SAMPLES = 8
DEFAULT_COARSE_PEAK = 60.0
DEFAULT_MIN_MATCH = 0.85
DEFAULT_APART = 80
DEFAULT_MIN_FILL = 0.90
DEFAULT_OLD_FILL_THRESHOLD = 0.0
DEFAULT_NEW_FILL_THRESHOLD = 1.0
DEFAULT_MAX_MISSING_DISTANCE = 200.0
DEFAULT_MIN_PLACES = 10
DEFAULT_OUTLIER_PASSES = 2
DEFAULT_LOO_STRIDE = 5
DEFAULT_FINE_METHOD = "least-squares"
DEFAULT_UPSAMPLE = 20
DEFAULT_MIN_Z_SPAN = 1500.0
DEFAULT_MIN_STD = 1.0
DEFAULT_FINE_ROUNDS = 6
DEFAULT_FINE_MARGIN = 8
DEFAULT_FINE_SIGMA = 1.0
DEFAULT_OUTLIER_MIN_PX = 0.6
DEFAULT_OUTLIER_MEDIAN_MULT = 3.0
DEFAULT_FIELD_WIDTH = 130.0
DEFAULT_PHASE_POWER = 0.7

FloatArray = NDArray[np.floating]
BoolArray = NDArray[np.bool_]

_POOLS: dict[int, ThreadPoolExecutor] = {}
_WORKER_OLD: VolumeReader | None = None
_WORKER_NEW: VolumeReader | None = None


class VolumeReader(Protocol):
    """Minimal 3D volume interface required for surface transfer."""

    shape: tuple[int, int, int]

    def box(
        self, corner_zyx: Sequence[int], size_zyx: int | Sequence[int]
    ) -> np.ndarray:
        """Read a ``(dz, dy, dx)`` box starting at ``corner_zyx``; zero outside."""

    def forget(self) -> None:
        """Release any transient chunk cache held by the reader."""


@dataclass
class SurfaceTransferResult:
    """In-memory output of :func:`transfer_surface`."""

    moved_zyx: NDArray[np.float64]
    valid_mask: BoolArray
    lost_mask: BoolArray
    measured_places_zyx: NDArray[np.float64]
    measured_shifts_zyx: NDArray[np.float64]
    loo_errors: NDArray[np.float64]
    report: dict[str, Any]


def _thread_pool() -> ThreadPoolExecutor:
    """Return a per-PID thread pool so forked worker processes stay isolated."""
    return _POOLS.setdefault(os.getpid(), ThreadPoolExecutor(max_workers=32))


def _is_local_path(path: str | os.PathLike[str]) -> bool:
    raw = os.fspath(path)
    if raw.startswith(("http://", "https://", "s3://")):
        return False
    return raw.startswith(("/", ".")) or os.path.exists(raw)


def _read_bytes(
    path: str | os.PathLike[str],
    span: tuple[int, int] | None = None,
    *,
    store_url: str = DEFAULT_STORE_URL,
    tries: int = 5,
    timeout: float = 20.0,
) -> bytes | None:
    """Read a full file or byte range from disk or HTTP(S)/open-data storage."""
    raw = os.fspath(path)
    if _is_local_path(raw):
        if not os.path.exists(raw):
            return None
        with open(raw, "rb") as handle:
            if span is not None:
                start, end = span
                if start < 0:
                    handle.seek(start, os.SEEK_END)
                    return handle.read(-start)
                handle.seek(start, os.SEEK_SET)
                return handle.read(end - start + 1)
            return handle.read()

    if raw.startswith(("http://", "https://")):
        url = raw
    elif raw.startswith("s3://"):
        raise ValueError(
            f"direct s3:// URLs require vc_reader or an HTTPS URL; got {raw!r}"
        )
    else:
        url = store_url.rstrip("/") + "/" + raw.lstrip("/")

    headers: dict[str, str] = {}
    if span is not None:
        start, end = span
        headers["Range"] = f"bytes={start}" if start < 0 else f"bytes={start}-{end}"

    last_error: Exception | None = None
    for attempt in range(max(1, tries)):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 404):
                return None
            last_error = exc
        except Exception as exc:  # pragma: no cover - transient network retry
            last_error = exc
        if attempt + 1 < tries:
            time.sleep(0.5 * (2**attempt))
    raise OSError(f"could not read {url}") from last_error


def _load_vc_delta3d_unpacker() -> Callable[[bytes, tuple[int, int, int]], np.ndarray]:
    """Load the ``vc-delta3d`` chunk decoder via Python package or ``VC_DELTA3D_LIB``."""
    lib_path = os.environ.get("VC_DELTA3D_LIB")
    if not lib_path:
        from vc_delta3d import Delta3D

        codec = Delta3D()

        def _unpack_py(blob: bytes, chunk_shape: tuple[int, int, int]) -> np.ndarray:
            decoded = bytes(codec.decode(blob))
            return np.frombuffer(decoded, dtype=np.uint8).reshape(chunk_shape)

        return _unpack_py

    fn = ctypes.CDLL(lib_path).vc_decompress
    fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    fn.restype = ctypes.c_int

    def _unpack_ctypes(blob: bytes, chunk_shape: tuple[int, int, int]) -> np.ndarray:
        out = np.empty(chunk_shape, dtype=np.uint8)
        if fn(blob, len(blob), out.ctypes.data, out.nbytes) != 1:
            raise ValueError("vc-delta3d failed to decompress chunk")
        return out

    return _unpack_ctypes


class ArrayVolume:
    """In-memory 3D array wrapper satisfying :class:`VolumeReader`."""

    def __init__(self, array: np.ndarray) -> None:
        arr = np.asarray(array)
        if arr.ndim != 3:
            raise ValueError(f"expected a 3D volume, got shape {arr.shape}")
        self._array = arr
        self.shape = tuple(int(v) for v in arr.shape)  # type: ignore[assignment]

    def box(
        self, corner_zyx: Sequence[int], size_zyx: int | Sequence[int]
    ) -> np.ndarray:
        origin = [int(v) for v in corner_zyx]
        dims = (
            [int(size_zyx)] * 3
            if np.isscalar(size_zyx)
            else [int(v) for v in size_zyx]
        )
        out = np.zeros(dims, dtype=self._array.dtype)
        src_slices = []
        dst_slices = []
        for axis in range(3):
            lo = max(0, origin[axis])
            hi = min(self.shape[axis], origin[axis] + dims[axis])
            if lo >= hi:
                return out
            src_slices.append(slice(lo, hi))
            dst_slices.append(slice(lo - origin[axis], hi - origin[axis]))
        out[tuple(dst_slices)] = self._array[tuple(src_slices)]
        return out

    def forget(self) -> None:
        return None


class ScanVolume:
    """Read 3D boxes from a local or remote OME-Zarr / ``.vcd3d.zarr`` volume.

    Supports:
    - Plain Zarr v2 ``uint8`` arrays (uncompressed or any ``numcodecs`` codec).
    - Packed Zarr v3 ``.vcd3d.zarr`` shards decoded with ``vc-delta3d``.
    - Optional fallback via ``vc_reader.reader.open_group`` or ``zarr.open_group``
      for other local Zarr v2/v3 layouts when those packages are installed.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        level: int = 0,
        *,
        store_url: str = DEFAULT_STORE_URL,
        tries: int = 5,
        timeout: float = 20.0,
    ) -> None:
        raw = os.fspath(path)
        if os.path.isdir(raw):
            raw = os.path.abspath(raw)
        self.path = raw.rstrip("/")
        self.level = int(level)
        self.store_url = store_url
        self.tries = tries
        self.timeout = timeout
        self.root = f"{self.path}/{self.level}"
        self.packed = self.path.endswith(".vcd3d.zarr")
        self._cache: dict[tuple[int, int, int], np.ndarray | None] = {}
        self._shard_index: dict[tuple[int, int, int], Any] = {}
        self._lock = threading.Lock()
        self._fallback_array: Any = None
        self._codec: Any = None
        self._unpack: Callable[[bytes, tuple[int, int, int]], np.ndarray] | None = None
        self.sep = "."
        self.per_shard: tuple[int, int, int] = (1, 1, 1)

        meta_name = "zarr.json" if self.packed else ".zarray"
        meta_bytes = self._read(f"{self.root}/{meta_name}")
        if meta_bytes is None and not self.packed and _is_local_path(self.path):
            self._init_local_fallback()
            return
        if meta_bytes is None:
            raise FileNotFoundError(f"volume metadata not found: {self.root}/{meta_name}")

        meta = json.loads(meta_bytes)
        self.shape = tuple(int(v) for v in meta["shape"])  # type: ignore[assignment]
        if len(self.shape) != 3:
            raise ValueError(f"expected 3D volume at {self.root}, got {self.shape}")

        if self.packed:
            shard_shape = tuple(
                int(v) for v in meta["chunk_grid"]["configuration"]["chunk_shape"]
            )
            self.chunks = tuple(
                int(v) for v in meta["codecs"][0]["configuration"]["chunk_shape"]
            )
            if any(s % c != 0 for s, c in zip(shard_shape, self.chunks)):
                raise ValueError(
                    f"shard shape {shard_shape} is not divisible by chunk shape {self.chunks}"
                )
            self.per_shard = tuple(s // c for s, c in zip(shard_shape, self.chunks))  # type: ignore[assignment]
            self._unpack = _load_vc_delta3d_unpacker()
        else:
            if meta.get("dtype") != "|u1":
                if _is_local_path(self.path):
                    self._init_local_fallback()
                    return
                raise ValueError(
                    f"only 8-bit |u1 remote Zarr volumes are supported; got {meta.get('dtype')!r}"
                )
            self.chunks = tuple(int(v) for v in meta["chunks"])
            self.sep = str(meta.get("dimension_separator", "."))
            order = meta.get("order", "C")
            if order != "C":
                if _is_local_path(self.path):
                    self._init_local_fallback()
                    return
                raise ValueError(f"unsupported Zarr array order {order!r}")
            compressor = meta.get("compressor")
            if compressor is not None:
                import numcodecs

                self._codec = numcodecs.get_codec(compressor)

    def _init_local_fallback(self) -> None:
        """Open a local Zarr volume with optional ``vc_reader`` or ``zarr``."""
        errors: list[str] = []
        try:
            from vc_reader.reader import open_group

            group = open_group(Path(self.path))
            arr = group[str(self.level)]
            self._fallback_array = arr
            self.shape = tuple(int(v) for v in arr.shape)  # type: ignore[assignment]
            self.chunks = tuple(int(v) for v in getattr(arr, "chunks", self.shape))
            return
        except Exception as exc:
            errors.append(f"vc_reader: {type(exc).__name__}: {exc}")

        try:
            import zarr

            group = zarr.open_group(self.path, mode="r")
            arr = group[str(self.level)]
            self._fallback_array = arr
            self.shape = tuple(int(v) for v in arr.shape)  # type: ignore[assignment]
            self.chunks = tuple(int(v) for v in getattr(arr, "chunks", self.shape))
            return
        except Exception as exc:
            errors.append(f"zarr: {type(exc).__name__}: {exc}")

        raise FileNotFoundError(
            f"could not open local Zarr volume {self.root} ({'; '.join(errors)})"
        )

    def _read(self, rel_or_abs: str, span: tuple[int, int] | None = None) -> bytes | None:
        return _read_bytes(
            rel_or_abs,
            span=span,
            store_url=self.store_url,
            tries=self.tries,
            timeout=self.timeout,
        )

    def _load_shard_index(self, key: tuple[int, int, int]) -> np.ndarray | None:
        with self._lock:
            entry = self._shard_index.setdefault(key, [threading.Lock(), 0])
        with entry[0]:
            if isinstance(entry[1], int):
                pz, py, px = self.per_shard
                footer_bytes = pz * py * px * 16 + 4
                blob = self._read(
                    f"{self.root}/c/{key[0]}/{key[1]}/{key[2]}",
                    span=(-footer_bytes, 0),
                )
                entry[1] = (
                    None
                    if blob is None
                    else np.frombuffer(blob[:-4], dtype="<u8").reshape(pz, py, px, 2)
                )
            return entry[1]

    def chunk(self, key: tuple[int, int, int]) -> np.ndarray | None:
        """Fetch and decode one chunk, or return ``None`` if empty/out-of-bounds."""
        with self._lock:
            if key in self._cache:
                return self._cache[key]

        cz, cy, cx = self.chunks
        arr: np.ndarray | None = None
        if all(0 <= key[i] * self.chunks[i] < self.shape[i] for i in range(3)):
            if self.packed:
                shard_key = tuple(key[i] // self.per_shard[i] for i in range(3))
                index = self._load_shard_index(shard_key)  # type: ignore[arg-type]
                if index is not None:
                    local_idx = tuple(key[i] % self.per_shard[i] for i in range(3))
                    start, size = (int(v) for v in index[local_idx])
                    if start != (1 << 64) - 1 and self._unpack is not None:
                        blob = self._read(
                            f"{self.root}/c/{shard_key[0]}/{shard_key[1]}/{shard_key[2]}",
                            span=(start, start + size - 1),
                        )
                        if blob is not None:
                            arr = self._unpack(blob, (cz, cy, cx))
            else:
                chunk_path = f"{self.root}/" + self.sep.join(map(str, key))
                blob = self._read(chunk_path)
                if blob is not None and self._codec is not None:
                    blob = bytes(self._codec.decode(blob))
                expected = cz * cy * cx
                if blob is not None and len(blob) == expected:
                    arr = np.frombuffer(blob, dtype=np.uint8).reshape(cz, cy, cx)

        with self._lock:
            self._cache[key] = arr
        return arr

    def _chunk_keys(
        self, origin: Sequence[int], dims: Sequence[int]
    ) -> list[tuple[int, int, int]]:
        ranges = [
            range(
                origin[i] // self.chunks[i],
                (origin[i] + dims[i] - 1) // self.chunks[i] + 1,
            )
            for i in range(3)
        ]
        return [(z, y, x) for z in ranges[0] for y in ranges[1] for x in ranges[2]]

    def fetch(self, keys: Sequence[tuple[int, int, int]]) -> None:
        with self._lock:
            missing = [k for k in dict.fromkeys(keys) if k not in self._cache]
        if missing:
            list(_thread_pool().map(self.chunk, missing))

    def box(
        self, corner_zyx: Sequence[int], size_zyx: int | Sequence[int]
    ) -> np.ndarray:
        origin = [int(v) for v in corner_zyx]
        dims = (
            [int(size_zyx)] * 3
            if np.isscalar(size_zyx)
            else [int(v) for v in size_zyx]
        )
        if self._fallback_array is not None:
            out = np.zeros(dims, dtype=np.dtype(self._fallback_array.dtype))
            src_slices = []
            dst_slices = []
            for axis in range(3):
                lo = max(0, origin[axis])
                hi = min(self.shape[axis], origin[axis] + dims[axis])
                if lo >= hi:
                    return out
                src_slices.append(slice(lo, hi))
                dst_slices.append(slice(lo - origin[axis], hi - origin[axis]))
            out[tuple(dst_slices)] = np.asarray(self._fallback_array[tuple(src_slices)])
            return out

        out = np.zeros(dims, dtype=np.uint8)
        keys = self._chunk_keys(origin, dims)
        self.fetch(keys)
        for key in keys:
            with self._lock:
                chunk_arr = self._cache.get(key)
            if chunk_arr is None:
                continue
            lo = [max(origin[i], key[i] * self.chunks[i]) for i in range(3)]
            hi = [
                min(origin[i] + dims[i], (key[i] + 1) * self.chunks[i])
                for i in range(3)
            ]
            dst = tuple(slice(lo[i] - origin[i], hi[i] - origin[i]) for i in range(3))
            src = tuple(
                slice(lo[i] - key[i] * self.chunks[i], hi[i] - key[i] * self.chunks[i])
                for i in range(3)
            )
            out[dst] = chunk_arr[src]
        return out

    def forget(self) -> None:
        with self._lock:
            self._cache.clear()


def _normalize_box(arr: np.ndarray) -> np.ndarray:
    data = np.asarray(arr, dtype=np.float32)
    centered = data - float(data.mean())
    return centered / (float(centered.std()) + 1e-9)


def hann_window_3d(shape: tuple[int, int, int]) -> np.ndarray:
    """Separable interior Hann apodization window (no exact-zero boundary planes)."""
    window = np.ones(shape, dtype=np.float32)
    for axis, size in enumerate(shape):
        if size < 1:
            raise ValueError(f"window axis size must be positive; got {shape}")
        weights = np.hanning(size + 2)[1:-1].astype(np.float32)
        window = window * weights.reshape([-1 if j == axis else 1 for j in range(3)])
    return window


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    return float((_normalize_box(a) * _normalize_box(b)).mean())


def _safe_margin(shape: tuple[int, ...], margin: int) -> int:
    max_margin = max(0, (min(shape) - 4) // 2)
    return max(0, min(int(margin), max_margin))


def coarse_shift(
    old_box: np.ndarray,
    new_box: np.ndarray,
    *,
    min_std: float = DEFAULT_MIN_STD,
    phase_power: float = DEFAULT_PHASE_POWER,
) -> tuple[NDArray[np.int64], float]:
    """Estimate whole-voxel shift ``s`` so ``new(p + s)`` matches ``old(p)``.

    Returns ``(shift_zyx_int, peak_to_std)``.  Uses Hann-windowed 3D FFT
    phase-weighted cross-correlation (``|C|^phase_power``).
    """
    a = np.asarray(old_box, dtype=np.float32)
    b = np.asarray(new_box, dtype=np.float32)
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError(f"expected matching 3D boxes; got {a.shape} and {b.shape}")
    if float(a.std()) < min_std or float(b.std()) < min_std:
        return np.zeros(3, dtype=np.int64), 0.0

    window = hann_window_3d(a.shape)  # type: ignore[arg-type]
    fa = np.fft.rfftn(_normalize_box(a) * window)
    cross = np.fft.rfftn(_normalize_box(b) * window) * fa.conj()
    cross /= (np.abs(cross) ** phase_power) + 1e-9
    surface = np.fft.irfftn(cross, s=a.shape, axes=(0, 1, 2))
    peak_idx = np.array(np.unravel_index(int(np.argmax(surface)), surface.shape))
    dims = np.array(a.shape)
    shift_vec = np.where(peak_idx > dims // 2, peak_idx - dims, peak_idx).astype(
        np.int64
    )
    peak_ratio = float(surface.max() / (surface.std() + 1e-9))
    return shift_vec, peak_ratio


def fine_shift_least_squares(
    old_box: np.ndarray,
    new_box: np.ndarray,
    *,
    rounds: int = DEFAULT_FINE_ROUNDS,
    margin: int = DEFAULT_FINE_MARGIN,
    sigma: float = DEFAULT_FINE_SIGMA,
    min_std: float = DEFAULT_MIN_STD,
) -> tuple[NDArray[np.float64], float]:
    """Sub-voxel shift ``s`` via iterative Gauss-Newton least-squares optical flow.

    Sign convention: ``new(p + s)`` matches ``old(p)``.  Returns
    ``(shift_zyx, pearson_corr)`` evaluated over the cropped interior box.
    """
    a_raw = np.asarray(old_box, dtype=np.float32)
    b_raw = np.asarray(new_box, dtype=np.float32)
    if a_raw.shape != b_raw.shape or a_raw.ndim != 3:
        raise ValueError(
            f"expected matching 3D boxes; got {a_raw.shape} and {b_raw.shape}"
        )
    if float(a_raw.std()) < min_std or float(b_raw.std()) < min_std:
        return np.zeros(3, dtype=np.float64), 0.0

    m = _safe_margin(a_raw.shape, margin)
    inside = (slice(m, -m if m > 0 else None),) * 3
    a = gaussian_filter(a_raw, sigma) if sigma > 0 else a_raw
    b = gaussian_filter(b_raw, sigma) if sigma > 0 else b_raw
    norm_a = _normalize_box(a[inside])

    shift_vec = np.zeros(3, dtype=np.float64)
    corr = 0.0
    for _ in range(max(1, rounds)):
        warped = nd_shift(b, -shift_vec, order=1, mode="nearest")
        warped_in = warped[inside]
        q_std = float(warped_in.std()) + 1e-9
        norm_q = (warped_in - float(warped_in.mean())) / q_std
        grads = [grad[inside] / q_std for grad in np.gradient(warped)]
        hess = np.array(
            [[float((gx * gy).sum()) for gy in grads] for gx in grads],
            dtype=np.float64,
        )
        rhs = np.array(
            [float((gx * (norm_a - norm_q)).sum()) for gx in grads],
            dtype=np.float64,
        )
        reg = np.eye(3, dtype=np.float64) * (1e-9 + 1e-6 * float(np.trace(hess)))
        try:
            step = np.linalg.solve(hess + reg, rhs)
        except np.linalg.LinAlgError:
            return shift_vec, 0.0
        if not np.all(np.isfinite(step)):
            return shift_vec, 0.0
        shift_vec += np.clip(step, -1.0, 1.0)
        corr = float((norm_a * norm_q).mean())
        if float(np.abs(step).max()) < 1e-3:
            break

    final_q = nd_shift(b, -shift_vec, order=1, mode="nearest")[inside]
    corr = _pearson_corr(a[inside], final_q)
    return shift_vec, corr


def _upsampled_peak_idft(
    cross_spectrum: np.ndarray,
    coarse_zyx: NDArray[np.int64],
    upsample: int,
) -> NDArray[np.float64]:
    """Refine an integer FFT correlation peak to ``1 / upsample`` voxel."""
    span = 1.0
    offsets = [
        np.linspace(float(c) - span, float(c) + span, int(2 * span * upsample) + 1)
        for c in coarse_zyx
    ]
    kernels = [
        np.exp(2j * np.pi * np.outer(offsets[axis], np.fft.fftfreq(size)))
        for axis, size in enumerate(cross_spectrum.shape)
    ]
    # Matches numpy.fft.ifftn sign (+2*pi*i*k*t) so cross = F(new) * conj(F(old)) peaks at +s.
    acc = np.tensordot(kernels[0], cross_spectrum, axes=([1], [0]))
    acc = np.tensordot(kernels[1], acc, axes=([1], [1])).transpose(1, 0, 2)
    acc = np.tensordot(kernels[2], acc, axes=([1], [2])).transpose(1, 2, 0)
    surface = np.real(acc)
    peak = np.unravel_index(int(np.argmax(surface)), surface.shape)
    return np.array([offsets[axis][peak[axis]] for axis in range(3)], dtype=np.float64)


def fine_shift_phase_correlation(
    old_box: np.ndarray,
    new_box: np.ndarray,
    *,
    upsample: int = DEFAULT_UPSAMPLE,
    margin: int = DEFAULT_FINE_MARGIN,
    sigma: float = DEFAULT_FINE_SIGMA,
    phase_power: float = DEFAULT_PHASE_POWER,
    min_std: float = DEFAULT_MIN_STD,
) -> tuple[NDArray[np.float64], float]:
    """Pure-NumPy 3D phase-correlation shift ``s`` with upsampled IDFT refinement.

    Sign convention: ``new(p + s)`` matches ``old(p)``.  Returns
    ``(shift_zyx, pearson_corr)`` with ``pearson_corr`` computed on the cropped
    interior box after shifting ``new_box`` back by ``-s`` so scores match the
    same ``min_match`` scale as :func:`fine_shift_least_squares`.
    """
    a_raw = np.asarray(old_box, dtype=np.float32)
    b_raw = np.asarray(new_box, dtype=np.float32)
    if a_raw.shape != b_raw.shape or a_raw.ndim != 3:
        raise ValueError(
            f"expected matching 3D boxes; got {a_raw.shape} and {b_raw.shape}"
        )
    if float(a_raw.std()) < min_std or float(b_raw.std()) < min_std:
        return np.zeros(3, dtype=np.float64), 0.0

    window = hann_window_3d(a_raw.shape)  # type: ignore[arg-type]
    fa = np.fft.fftn(_normalize_box(a_raw) * window)
    fb = np.fft.fftn(_normalize_box(b_raw) * window)
    cross = fb * np.conj(fa)
    if phase_power > 0:
        cross = cross / ((np.abs(cross) ** phase_power) + 1e-9)
    surface = np.real(np.fft.ifftn(cross))
    peak_idx = np.array(np.unravel_index(int(np.argmax(surface)), surface.shape))
    dims = np.array(a_raw.shape)
    coarse_vec = np.where(peak_idx > dims // 2, peak_idx - dims, peak_idx).astype(
        np.int64
    )
    if upsample > 1:
        shift_vec = _upsampled_peak_idft(cross, coarse_vec, int(upsample))
    else:
        shift_vec = coarse_vec.astype(np.float64)

    m = _safe_margin(a_raw.shape, margin)
    inside = (slice(m, -m if m > 0 else None),) * 3
    a = gaussian_filter(a_raw, sigma) if sigma > 0 else a_raw
    b = gaussian_filter(b_raw, sigma) if sigma > 0 else b_raw
    warped = nd_shift(b, -shift_vec, order=1, mode="nearest")
    return shift_vec, _pearson_corr(a[inside], warped[inside])


def estimate_fine_shift(
    old_box: np.ndarray,
    new_box: np.ndarray,
    *,
    method: str = DEFAULT_FINE_METHOD,
    upsample: int = DEFAULT_UPSAMPLE,
    margin: int = DEFAULT_FINE_MARGIN,
    sigma: float = DEFAULT_FINE_SIGMA,
    rounds: int = DEFAULT_FINE_ROUNDS,
    min_std: float = DEFAULT_MIN_STD,
) -> tuple[NDArray[np.float64], float]:
    """Dispatch local sub-voxel shift estimation."""
    if method == "least-squares":
        return fine_shift_least_squares(
            old_box,
            new_box,
            rounds=rounds,
            margin=margin,
            sigma=sigma,
            min_std=min_std,
        )
    if method == "phase-correlation":
        return fine_shift_phase_correlation(
            old_box,
            new_box,
            upsample=upsample,
            margin=margin,
            sigma=sigma,
            min_std=min_std,
        )
    raise ValueError(
        f"unknown fine shift method {method!r}; expected 'least-squares' or 'phase-correlation'"
    )


def fit_global_linear_field(
    places_zyx: np.ndarray, shifts_zyx: np.ndarray
) -> Callable[[np.ndarray], NDArray[np.float64]]:
    """Fit a single global affine shift model ``s(p) = A * p + b``."""
    p = np.asarray(places_zyx, dtype=np.float64)
    s = np.asarray(shifts_zyx, dtype=np.float64)
    design = np.column_stack([p / 1000.0, np.ones(len(p), dtype=np.float64)])
    coeffs = np.linalg.lstsq(design, s, rcond=None)[0]

    def _eval(at_zyx: np.ndarray) -> NDArray[np.float64]:
        pts = np.atleast_2d(np.asarray(at_zyx, dtype=np.float64))
        x = np.column_stack([pts / 1000.0, np.ones(len(pts), dtype=np.float64)])
        return x @ coeffs

    return _eval


def local_linear_field(
    places_zyx: np.ndarray,
    shifts_zyx: np.ndarray,
    at_zyx: np.ndarray,
    *,
    width: float = DEFAULT_FIELD_WIDTH,
) -> NDArray[np.float64]:
    """Evaluate a Gaussian-weighted local linear shift field at ``at_zyx``."""
    places = np.asarray(places_zyx, dtype=np.float64)
    shifts = np.asarray(shifts_zyx, dtype=np.float64)
    targets = np.asarray(at_zyx, dtype=np.float64)
    if len(places) == 0:
        raise ValueError("local_linear_field requires at least one measured site")
    if len(targets) == 0:
        return np.empty((0, 3), dtype=np.float64)

    out = np.empty((len(targets), 3), dtype=np.float64)
    ridge = np.diag([0.5, 0.5, 0.5, 1e-9])
    for start in range(0, len(targets), 512):
        batch = targets[start : start + 512]
        delta = (places[None, :, :] - batch[:, None, :]) / float(width)
        weights = np.exp(-0.5 * (delta**2).sum(axis=-1)) + 1e-9
        design = np.concatenate(
            [delta, np.ones(delta.shape[:2] + (1,), dtype=np.float64)], axis=-1
        )
        weighted_t = (design * weights[..., None]).swapaxes(1, 2)
        lhs = weighted_t @ design + ridge
        rhs = weighted_t @ shifts
        out[start : start + 512] = np.linalg.solve(lhs, rhs)[:, 3]
    return out


def filter_local_outliers(
    places_zyx: np.ndarray,
    shifts_zyx: np.ndarray,
    width: float,
    *,
    passes: int = DEFAULT_OUTLIER_PASSES,
    min_threshold: float = DEFAULT_OUTLIER_MIN_PX,
    median_mult: float = DEFAULT_OUTLIER_MEDIAN_MULT,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64], int]:
    """Drop sites that disagree with their Gaussian-weighted local linear neighbors."""
    p = np.asarray(places_zyx, dtype=np.float64)
    s = np.asarray(shifts_zyx, dtype=np.float64)
    kept_idx = np.arange(len(p), dtype=np.int64)
    for _ in range(max(0, int(passes))):
        if len(p) < 2:
            break
        pred = local_linear_field(p, s, p, width=0.7 * float(width))
        err = np.linalg.norm(pred - s, axis=1)
        thresh = max(float(min_threshold), float(median_mult) * float(np.median(err)))
        keep = err < thresh
        if int(keep.sum()) < 2:
            break
        p = p[keep]
        s = s[keep]
        kept_idx = kept_idx[keep]
    dropped = int(len(places_zyx) - len(p))
    return p, s, kept_idx, dropped


def estimate_initial_shift(
    places_zyx: np.ndarray,
    looks_zyx_peak: np.ndarray,
    *,
    min_peak: float = DEFAULT_COARSE_PEAK,
    min_z_span: float = DEFAULT_MIN_Z_SPAN,
) -> Callable[[np.ndarray], NDArray[np.int64]]:
    """Build a coarse integer shift predictor as a function of height ``z``."""
    looks = np.asarray(looks_zyx_peak, dtype=np.float64)
    good = looks[:, 3] > float(min_peak)
    if int(good.sum()) < 2:
        raise ValueError(
            f"only {int(good.sum())} coarse box matches exceeded peak ratio {min_peak}; "
            "are --old and --new reconstructions of the same scan?"
        )
    z = np.asarray(places_zyx, dtype=np.float64)[good, 0]
    shifts = looks[good, :3]
    if int(good.sum()) < 3 or float(np.ptp(z)) < float(min_z_span):
        median_shift = np.median(shifts, axis=0)
        return lambda pts: np.round(np.tile(median_shift, (len(pts), 1))).astype(
            np.int64
        )
    fits = np.array([np.polyfit(z, shifts[:, axis], 1) for axis in range(3)])
    return lambda pts: np.round(
        fits[:, 0] * np.asarray(pts, dtype=np.float64)[:, :1] + fits[:, 1]
    ).astype(np.int64)


def estimate_cell_spacing(positions_zyx: np.ndarray) -> float:
    """Estimate median voxel spacing between adjacent valid surface vertices."""
    diffs = []
    for axis in (0, 1):
        if positions_zyx.shape[axis] < 2:
            continue
        step = np.linalg.norm(np.diff(positions_zyx, axis=axis), axis=-1)
        finite = step[np.isfinite(step)]
        if finite.size:
            diffs.append(float(np.median(finite)))
    if not diffs:
        raise ValueError("cannot estimate cell spacing from fewer than 2 valid cells")
    return float(np.median(diffs))


def sample_sheet_sites(
    positions_zyx: np.ndarray, *, apart: float = DEFAULT_APART
) -> tuple[NDArray[np.float64], list[NDArray[np.float64]], float]:
    """Subsample valid vertices onto an ``apart``-voxel grid grouped by neighborhood."""
    cell = estimate_cell_spacing(positions_zyx)
    eff_apart = max(float(apart), cell)
    valid = np.isfinite(positions_zyx[..., 0])
    rows, cols = np.where(valid)
    if rows.size == 0:
        raise ValueError("surface contains no valid finite vertices")

    stride = max(1, round(eff_apart / cell))
    col_bins = int(cols.max() // stride) + 1
    grid_key = (rows // stride).astype(np.int64) * col_bins + (cols // stride).astype(
        np.int64
    )
    _, unique_idx = np.unique(grid_key, return_index=True)
    order = np.lexsort(
        (
            cols[unique_idx] // stride,
            rows[unique_idx] // stride,
            cols[unique_idx] // (6 * stride),
            rows[unique_idx] // (6 * stride),
        )
    )
    selected = unique_idx[order]
    places = positions_zyx[rows[selected], cols[selected]].astype(np.float64)

    group_col_bins = int(cols.max() // (6 * stride)) + 1
    group_key = (rows[selected] // (6 * stride)).astype(np.int64) * group_col_bins + (
        cols[selected] // (6 * stride)
    ).astype(np.int64)
    cuts = np.flatnonzero(np.diff(group_key)) + 1
    groups = [g for g in np.split(places, cuts) if len(g) > 0]
    return places, groups, eff_apart


def positions_from_surface(surface: Any) -> NDArray[np.float64]:
    """Convert a ``vesuvius.tifxyz_label_transfer.core.Surface`` to ``(H, W, 3)`` ZYX."""
    pos = np.stack(
        [
            np.asarray(surface.z, dtype=np.float64),
            np.asarray(surface.y, dtype=np.float64),
            np.asarray(surface.x, dtype=np.float64),
        ],
        axis=-1,
    )
    valid = np.isfinite(pos).all(axis=-1) & (pos >= 0).all(axis=-1) & ~(pos == 0).all(axis=-1)
    if getattr(surface, "valid", None) is not None:
        valid &= np.asarray(surface.valid, dtype=bool)
    pos[~valid] = np.nan
    return pos


def load_tifxyz(
    folder: str | os.PathLike[str],
    *,
    store_url: str = DEFAULT_STORE_URL,
    use_mask: bool = True,
) -> tuple[NDArray[np.float64], dict[str, Any], NDArray[np.uint8] | None]:
    """Load a ``tifxyz`` directory as ``(positions_zyx, meta, mask_or_none)``.

    Invalid coordinates (non-finite, negative, or uninitialized ``(0, 0, 0)``)
    are converted to ``NaN``.  If ``mask.png`` exists and ``use_mask`` is true,
    pixels with ``mask == 0`` are also marked ``NaN``.
    """
    raw = os.fspath(folder)
    if os.path.isdir(raw):
        raw = os.path.abspath(raw)
    base = raw.rstrip("/")

    meta_bytes = _read_bytes(f"{base}/meta.json", store_url=store_url)
    if meta_bytes is None:
        raise FileNotFoundError(f"no tifxyz meta.json found at {base}")
    meta = json.loads(meta_bytes)

    arrays = []
    for axis in "zyx":
        axis_bytes = _read_bytes(f"{base}/{axis}.tif", store_url=store_url)
        if axis_bytes is None:
            raise FileNotFoundError(f"no tifxyz {axis}.tif found at {base}")
        arrays.append(tifffile.imread(io.BytesIO(axis_bytes)).astype(np.float64))
    pos = np.stack(arrays, axis=-1)
    valid = np.isfinite(pos).all(axis=-1) & (pos >= 0).all(axis=-1) & ~(pos == 0).all(axis=-1)

    mask_arr: NDArray[np.uint8] | None = None
    mask_bytes = _read_bytes(f"{base}/mask.png", store_url=store_url)
    if mask_bytes is not None:
        loaded_mask = np.array(Image.open(io.BytesIO(mask_bytes)))
        if loaded_mask.shape[:2] == pos.shape[:2]:
            if loaded_mask.ndim == 3:
                loaded_mask = loaded_mask[..., 0]
            mask_arr = loaded_mask.astype(np.uint8, copy=True)
            if use_mask:
                valid &= mask_arr > 0

    pos[~valid] = np.nan
    return pos, meta, mask_arr


def save_tifxyz(
    folder: str | os.PathLike[str],
    positions_zyx: np.ndarray,
    meta: dict[str, Any],
    *,
    mask: np.ndarray | None = None,
    source_folder: str | os.PathLike[str] | None = None,
    write_mask: bool = False,
    store_url: str = DEFAULT_STORE_URL,
) -> None:
    """Save a transferred ``tifxyz`` directory, preserving and zeroing ``mask.png``."""
    out_dir = Path(folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    pos = np.asarray(positions_zyx, dtype=np.float64)
    ok = np.isfinite(pos).all(axis=-1)

    for axis_idx, axis_name in enumerate("zyx"):
        values = np.where(ok, pos[..., axis_idx], -1.0).astype(np.float32)
        tifffile.imwrite(out_dir / f"{axis_name}.tif", values)

    out_meta = dict(meta)
    if ok.any():
        out_meta["bbox"] = [
            pos[ok].min(axis=0)[::-1].tolist(),
            pos[ok].max(axis=0)[::-1].tolist(),
        ]
    else:
        out_meta["bbox"] = None
    (out_dir / "meta.json").write_text(
        json.dumps(out_meta, indent=1) + "\n", encoding="utf-8"
    )

    out_mask: NDArray[np.uint8] | None = None
    if mask is not None and mask.shape[:2] == pos.shape[:2]:
        out_mask = np.asarray(mask, dtype=np.uint8).copy()
    elif source_folder is not None:
        src = os.fspath(source_folder)
        if os.path.isdir(src):
            src = os.path.abspath(src)
        mask_bytes = _read_bytes(f"{src.rstrip('/')}/mask.png", store_url=store_url)
        if mask_bytes is not None:
            im = Image.open(io.BytesIO(mask_bytes))
            if (im.height, im.width) == pos.shape[:2]:
                arr = np.array(im)
                if arr.ndim == 3:
                    arr = arr[..., 0]
                out_mask = arr.astype(np.uint8, copy=True)

    if out_mask is not None:
        out_mask[~ok] = 0
        Image.fromarray(out_mask).save(out_dir / "mask.png")
    elif write_mask:
        Image.fromarray(np.where(ok, 255, 0).astype(np.uint8)).save(
            out_dir / "mask.png"
        )


def _init_worker(
    old_path: str, new_path: str, level: int, store_url: str
) -> None:
    global _WORKER_OLD, _WORKER_NEW
    _WORKER_OLD = ScanVolume(old_path, level=level, store_url=store_url)
    _WORKER_NEW = ScanVolume(new_path, level=level, store_url=store_url)


def _coarse_job(args: tuple[NDArray[np.float64], int, float]) -> tuple[float, float, float, float]:
    assert _WORKER_OLD is not None and _WORKER_NEW is not None
    point, box_size, min_std = args
    corner = np.round(point).astype(np.int64) - box_size // 2
    old_box = _WORKER_OLD.box(corner, box_size)
    new_box = _WORKER_NEW.box(corner, box_size)
    shift_vec, peak = coarse_shift(old_box, new_box, min_std=min_std)
    _WORKER_OLD.forget()
    _WORKER_NEW.forget()
    return (float(shift_vec[0]), float(shift_vec[1]), float(shift_vec[2]), float(peak))


def _measure_group_job(
    args: tuple[
        NDArray[np.float64],
        NDArray[np.int64],
        int,
        float,
        float,
        float,
        str,
        int,
        int,
        float,
        int,
        float,
    ]
) -> list[tuple[float, float, float, float]]:
    assert _WORKER_OLD is not None and _WORKER_NEW is not None
    (
        group_places,
        group_guesses,
        cube,
        min_fill,
        old_thresh,
        new_thresh,
        method,
        upsample,
        margin,
        sigma,
        rounds,
        min_std,
    ) = args
    rows = _measure_group(
        _WORKER_OLD,
        _WORKER_NEW,
        group_places,
        group_guesses,
        cube=cube,
        min_fill=min_fill,
        old_fill_threshold=old_thresh,
        new_fill_threshold=new_thresh,
        method=method,
        upsample=upsample,
        margin=margin,
        sigma=sigma,
        rounds=rounds,
        min_std=min_std,
    )
    _WORKER_OLD.forget()
    _WORKER_NEW.forget()
    return rows


def _measure_group(
    old_vol: VolumeReader,
    new_vol: VolumeReader,
    group_places: np.ndarray,
    group_guesses: np.ndarray,
    *,
    cube: int,
    min_fill: float,
    old_fill_threshold: float,
    new_fill_threshold: float,
    method: str,
    upsample: int,
    margin: int,
    sigma: float,
    rounds: int,
    min_std: float,
) -> list[tuple[float, float, float, float]]:
    half = cube // 2
    out: list[tuple[float, float, float, float]] = []
    for point, s0 in zip(group_places, group_guesses):
        corner = np.round(point).astype(np.int64) - half
        old_box = old_vol.box(corner, cube)
        new_box = new_vol.box(corner + s0, cube)
        if (
            float((old_box > old_fill_threshold).mean()) < min_fill
            or float((new_box > new_fill_threshold).mean()) < min_fill
        ):
            out.append((float(s0[0]), float(s0[1]), float(s0[2]), 0.0))
            continue
        delta_s, corr = estimate_fine_shift(
            old_box,
            new_box,
            method=method,
            upsample=upsample,
            margin=margin,
            sigma=sigma,
            rounds=rounds,
            min_std=min_std,
        )
        total = delta_s + s0
        out.append((float(total[0]), float(total[1]), float(total[2]), float(corr)))
    return out


def transfer_surface(
    positions_zyx: np.ndarray,
    old: VolumeReader | str | os.PathLike[str],
    new: VolumeReader | str | os.PathLike[str],
    *,
    level: int = 0,
    store_url: str = DEFAULT_STORE_URL,
    processes: int = 1,
    apart: float = DEFAULT_APART,
    cube: int = DEFAULT_CUBE,
    coarse_box: int = DEFAULT_COARSE_BOX,
    coarse_samples: int = DEFAULT_COARSE_SAMPLES,
    min_coarse_peak: float = DEFAULT_COARSE_PEAK,
    min_z_span: float = DEFAULT_MIN_Z_SPAN,
    min_match: float = DEFAULT_MIN_MATCH,
    min_fill: float = DEFAULT_MIN_FILL,
    old_fill_threshold: float = DEFAULT_OLD_FILL_THRESHOLD,
    new_fill_threshold: float = DEFAULT_NEW_FILL_THRESHOLD,
    max_missing_distance: float | None = DEFAULT_MAX_MISSING_DISTANCE,
    min_places: int = DEFAULT_MIN_PLACES,
    outlier_passes: int = DEFAULT_OUTLIER_PASSES,
    loo_stride: int = DEFAULT_LOO_STRIDE,
    method: str = DEFAULT_FINE_METHOD,
    upsample: int = DEFAULT_UPSAMPLE,
    margin: int = DEFAULT_FINE_MARGIN,
    sigma: float = DEFAULT_FINE_SIGMA,
    rounds: int = DEFAULT_FINE_ROUNDS,
    min_std: float = DEFAULT_MIN_STD,
    initial_shift: Sequence[int] | None = None,
) -> SurfaceTransferResult:
    """Measure local ``72^3`` shifts along a ``tifxyz`` surface and transfer it."""
    t0 = time.perf_counter()
    pos = np.asarray(positions_zyx, dtype=np.float64)
    if pos.ndim != 3 or pos.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) ZYX surface positions, got {pos.shape}")
    if cube <= 0:
        raise ValueError(f"cube must be positive; got {cube}")
    if loo_stride < 2:
        raise ValueError(f"loo_stride must be >= 2; got {loo_stride}")

    ok = np.isfinite(pos).all(axis=-1)
    if not ok.any():
        raise ValueError("surface contains no valid finite vertices")
    cell = estimate_cell_spacing(pos)
    places, groups, eff_apart = sample_sheet_sites(pos, apart=apart)
    width = max(DEFAULT_FIELD_WIDTH, 0.8 * eff_apart)
    missing_cap = (
        2.5 * eff_apart
        if max_missing_distance is None
        else float(max_missing_distance)
    )

    use_pool = (
        int(processes) > 1
        and isinstance(old, (str, os.PathLike))
        and isinstance(new, (str, os.PathLike))
    )

    if use_pool:
        old_path = os.fspath(old)
        new_path = os.fspath(new)
        if os.path.isdir(old_path):
            old_path = os.path.abspath(old_path)
        if os.path.isdir(new_path):
            new_path = os.path.abspath(new_path)
        with Pool(
            int(processes),
            initializer=_init_worker,
            initargs=(old_path, new_path, int(level), store_url),
        ) as pool:
            if initial_shift is not None:
                s_init = np.round(np.asarray(initial_shift, dtype=np.float64)).astype(
                    np.int64
                )
                guess_fn: Callable[[np.ndarray], NDArray[np.int64]] = (
                    lambda pts: np.tile(s_init, (len(pts), 1))
                )
            else:
                z_order = np.argsort(places[:, 0])
                sample_idx = np.linspace(
                    0, len(z_order) - 1, min(int(coarse_samples), len(z_order))
                ).astype(np.int64)
                far = places[z_order[sample_idx]]
                looks = np.asarray(
                    pool.map(
                        _coarse_job,
                        [(pt, int(coarse_box), float(min_std)) for pt in far],
                        chunksize=1,
                    ),
                    dtype=np.float64,
                )
                guess_fn = estimate_initial_shift(
                    far, looks, min_peak=min_coarse_peak, min_z_span=min_z_span
                )
            job_args = [
                (
                    grp,
                    guess_fn(grp),
                    int(cube),
                    float(min_fill),
                    float(old_fill_threshold),
                    float(new_fill_threshold),
                    method,
                    int(upsample),
                    int(margin),
                    float(sigma),
                    int(rounds),
                    float(min_std),
                )
                for grp in groups
            ]
            measured_rows = [
                row for chunk in pool.map(_measure_group_job, job_args, chunksize=1) for row in chunk
            ]
    else:
        old_vol = (
            ScanVolume(old, level=level, store_url=store_url)
            if isinstance(old, (str, os.PathLike))
            else old
        )
        new_vol = (
            ScanVolume(new, level=level, store_url=store_url)
            if isinstance(new, (str, os.PathLike))
            else new
        )
        if initial_shift is not None:
            s_init = np.round(np.asarray(initial_shift, dtype=np.float64)).astype(
                np.int64
            )
            guess_fn = lambda pts: np.tile(s_init, (len(pts), 1))
        else:
            z_order = np.argsort(places[:, 0])
            sample_idx = np.linspace(
                0, len(z_order) - 1, min(int(coarse_samples), len(z_order))
            ).astype(np.int64)
            far = places[z_order[sample_idx]]
            looks_list = []
            for pt in far:
                corner = np.round(pt).astype(np.int64) - int(coarse_box) // 2
                s_coarse, peak = coarse_shift(
                    old_vol.box(corner, int(coarse_box)),
                    new_vol.box(corner, int(coarse_box)),
                    min_std=min_std,
                )
                looks_list.append(
                    (float(s_coarse[0]), float(s_coarse[1]), float(s_coarse[2]), float(peak))
                )
            looks = np.asarray(looks_list, dtype=np.float64)
            guess_fn = estimate_initial_shift(
                far, looks, min_peak=min_coarse_peak, min_z_span=min_z_span
            )

        measured_rows = []
        for grp in groups:
            measured_rows.extend(
                _measure_group(
                    old_vol,
                    new_vol,
                    grp,
                    guess_fn(grp),
                    cube=int(cube),
                    min_fill=float(min_fill),
                    old_fill_threshold=float(old_fill_threshold),
                    new_fill_threshold=float(new_fill_threshold),
                    method=method,
                    upsample=int(upsample),
                    margin=int(margin),
                    sigma=float(sigma),
                    rounds=int(rounds),
                    min_std=float(min_std),
                )
            )
            old_vol.forget()
            new_vol.forget()

    measured = np.asarray(measured_rows, dtype=np.float64)
    empty_count = int((measured[:, 3] == 0.0).sum())
    good = measured[:, 3] > float(min_match)
    low_match_count = int((~good & (measured[:, 3] > 0.0)).sum())
    matched_places = places[good]
    matched_shifts = measured[good, :3]
    if len(matched_places) < int(min_places):
        raise ValueError(
            f"only {len(matched_places)} of {len(places)} places matched above {min_match}; "
            f"need at least {min_places}"
        )

    kept_p, kept_s, _, dropped_outliers = filter_local_outliers(
        matched_places,
        matched_shifts,
        width=width,
        passes=outlier_passes,
    )
    if len(kept_p) < 2:
        raise ValueError(
            f"only {len(kept_p)} consistent sites remained after outlier filtering"
        )

    test_mask = (np.arange(len(kept_p)) % int(loo_stride)) == 0
    loo_pred = local_linear_field(
        kept_p[~test_mask], kept_s[~test_mask], kept_p[test_mask], width=width
    )
    loo_errors = np.linalg.norm(loo_pred - kept_s[test_mask], axis=1)

    global_fn = fit_global_linear_field(kept_p[~test_mask], kept_s[~test_mask])
    global_loo_errors = np.linalg.norm(
        global_fn(kept_p[test_mask]) - kept_s[test_mask], axis=1
    )

    moved = np.full_like(pos, np.nan, dtype=np.float64)
    moved[ok] = pos[ok] + local_linear_field(kept_p, kept_s, pos[ok], width=width)

    lost = np.zeros(ok.shape, dtype=bool)
    dist_to_measured = cKDTree(kept_p).query(pos[ok])[0]
    lost[ok] = dist_to_measured > missing_cap
    moved[lost] = np.nan
    valid_mask = ok & ~lost
    if not valid_mask.any():
        raise ValueError(
            f"all {int(ok.sum())} valid cells exceeded max_missing_distance={missing_cap}"
        )

    displacements = np.linalg.norm((moved - pos)[valid_mask], axis=1)
    report: dict[str, Any] = {
        "seconds": round(time.perf_counter() - t0, 2),
        "method": method,
        "cube_voxels": int(cube),
        "apart_voxels": round(float(eff_apart), 2),
        "max_missing_distance_voxels": round(float(missing_cap), 2),
        "min_match": float(min_match),
        "cells": int(ok.sum()),
        "voxels_between_cells": round(cell, 1),
        "cells_without_papyrus_on_the_new_scan": int(lost.sum()),
        "places_measured": int(len(places)),
        "places_empty_on_the_new_scan": empty_count,
        "places_dropped_low_match": low_match_count,
        "places_dropped_outliers": dropped_outliers,
        "places_used": int(len(kept_p)),
        "places_left_out_for_the_check": int(test_mask.sum()),
        "left_out_error_voxels": {
            "middle": round(float(np.median(loo_errors)), 3),
            "ninety_in_100": round(float(np.percentile(loo_errors, 90)), 3),
            "max": round(float(loo_errors.max()), 3),
        },
        "global_linear_left_out_error_voxels": {
            "middle": round(float(np.median(global_loo_errors)), 3),
            "ninety_in_100": round(float(np.percentile(global_loo_errors, 90)), 3),
            "max": round(float(global_loo_errors.max()), 3),
        },
        "moved_by_voxels": {
            "middle": round(float(np.median(displacements)), 2),
            "least": round(float(displacements.min()), 2),
            "most": round(float(displacements.max()), 2),
        },
    }
    return SurfaceTransferResult(
        moved_zyx=moved,
        valid_mask=valid_mask,
        lost_mask=lost,
        measured_places_zyx=kept_p,
        measured_shifts_zyx=kept_s,
        loo_errors=loo_errors,
        report=report,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = HyphenUnderscoreParser(
        description=(
            "Transfer a traced TIFXYZ surface mesh from an old CT reconstruction "
            "to a rebuilt volume using local 72^3 sub-voxel shifts."
        ),
    )
    parser.add_argument(
        "sheet",
        help="Input tifxyz directory (local path or open-data store key/URL).",
    )
    parser.add_argument("--old", required=True, help="Volume the sheet was traced on.")
    parser.add_argument("--new", required=True, help="Rebuilt volume of the same scan.")
    parser.add_argument("--out", required=True, help="Output directory for moved tifxyz and report.json.")
    parser.add_argument("--level", type=int, default=0, help="OME-Zarr pyramid level (default: 0).")
    parser.add_argument("--processes", type=int, default=8, help="Worker processes (default: 8).")
    parser.add_argument(
        "--apart",
        type=float,
        default=DEFAULT_APART,
        help=f"Target spacing in voxels between measured cubes (default: {DEFAULT_APART}).",
    )
    parser.add_argument(
        "--cube",
        type=int,
        default=DEFAULT_CUBE,
        help=f"Local shift measurement cube size in voxels (default: {DEFAULT_CUBE}).",
    )
    parser.add_argument(
        "--coarse-box",
        type=int,
        default=DEFAULT_COARSE_BOX,
        help=f"Initial coarse cross-correlation box size (default: {DEFAULT_COARSE_BOX}).",
    )
    parser.add_argument(
        "--min-match",
        type=float,
        default=DEFAULT_MIN_MATCH,
        help=f"Minimum post-shift Pearson correlation per cube (default: {DEFAULT_MIN_MATCH}).",
    )
    parser.add_argument(
        "--max-missing-distance",
        type=float,
        default=DEFAULT_MAX_MISSING_DISTANCE,
        help=(
            "Mask cells farther than this many voxels from every surviving measurement "
            f"(default: {DEFAULT_MAX_MISSING_DISTANCE})."
        ),
    )
    parser.add_argument(
        "--min-places",
        type=int,
        default=DEFAULT_MIN_PLACES,
        help=f"Minimum matched sites required to transfer the surface (default: {DEFAULT_MIN_PLACES}).",
    )
    parser.add_argument(
        "--method",
        choices=("least-squares", "phase-correlation"),
        default=DEFAULT_FINE_METHOD,
        help=f"Sub-voxel shift estimator (default: {DEFAULT_FINE_METHOD}).",
    )
    parser.add_argument(
        "--upsample",
        type=int,
        default=DEFAULT_UPSAMPLE,
        help=f"DFT upsampling factor for phase-correlation mode (default: {DEFAULT_UPSAMPLE}).",
    )
    parser.add_argument(
        "--initial-shift",
        type=int,
        nargs=3,
        metavar=("DZ", "DY", "DX"),
        default=None,
        help="Optional coarse integer shift override in (z, y, x) voxels.",
    )
    parser.add_argument(
        "--store-url",
        default=DEFAULT_STORE_URL,
        help=f"Base HTTPS URL for relative open-data keys (default: {DEFAULT_STORE_URL}).",
    )
    parser.add_argument(
        "--ignore-tifxyz-mask",
        action="store_true",
        help="Ignore an existing input mask.png when loading valid surface vertices.",
    )
    parser.add_argument(
        "--write-valid-mask",
        action="store_true",
        help="Always write mask.png even if the input surface had no mask.png.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    positions, meta, src_mask = load_tifxyz(
        args.sheet,
        store_url=args.store_url,
        use_mask=not args.ignore_tifxyz_mask,
    )
    result = transfer_surface(
        positions,
        args.old,
        args.new,
        level=args.level,
        store_url=args.store_url,
        processes=args.processes,
        apart=args.apart,
        cube=args.cube,
        coarse_box=args.coarse_box,
        min_match=args.min_match,
        max_missing_distance=args.max_missing_distance,
        min_places=args.min_places,
        method=args.method,
        upsample=args.upsample,
        initial_shift=args.initial_shift,
    )
    out_meta = dict(meta, moved_from=args.old, moved_to=args.new)
    save_tifxyz(
        args.out,
        result.moved_zyx,
        out_meta,
        mask=src_mask,
        source_folder=args.sheet,
        write_mask=bool(args.write_valid_mask or result.lost_mask.any()),
        store_url=args.store_url,
    )
    report = {
        "sheet": args.sheet,
        "old": args.old,
        "new": args.new,
        **result.report,
    }
    report_path = Path(args.out) / "report.json"
    report_path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
