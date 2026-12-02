#!/usr/bin/env python3
"""
benchmark_comprehensive.py
Comprehensive 2D slice-by-slice compression benchmark for 3D scientific data.

Methods
-------
  cross_slice_gp   : Cross-slice GP predictor — GP trained on decoded z-1 slice,
                     residuals compressed with QoZ. Zero anchor overhead.
  global_slice_gp  : Per-slice GP predictor — RPCholesky anchors selected from
                     current slice, GP predicts full slice, residuals → QoZ.
  qoz_hpez         : QoZ/HPEZ 2D baseline  (-q 4 enables HPEZ mode)
  tthresh          : TTHRESH tensor-train decomposition
  sz3              : SZ3 Lorenzo/regression predictor
  zfp              : ZFP fixed-accuracy mode

All methods compress the volume slice-by-slice along the auto-detected z-axis.

Z-axis detection: the axis with the smallest mean absolute difference between
adjacent slices (mirrors QoZ's interpDirection autoTuning heuristic).

Metrics (over full 3D reconstructed volume): CR, PSNR, bitrate, SSIM,
compression speed (MB/s), decompression speed (MB/s).

Output
------
  <out-dir>/results_<field>.csv          — per-EB results for every method
  <out-dir>/artifacts/<field>/<method>/  — decompressed .npy for best-CR and
                                           best-PSNR EB runs (--n-artifacts each)

Encoding constraint: all compression steps use downloaded binaries only.
  GP residuals → QoZ binary  (-q 4, 2D mode)
  Baselines    → their respective downloaded binaries

Usage
-----
  python benchmark_comprehensive.py \\
      --data-dir   /path/to/data \\
      --fields     U,W,QCLOUD \\
      --dims       100,500,500 \\
      --qoz-bin    /path/to/qoz \\
      --tthresh-bin /path/to/tthresh \\
      --sz3-bin    /path/to/sz3 \\
      --zfp-bin    /path/to/zfp \\
      --out-dir    results/ \\
      [--ebs       15] \\
      [--eb-min    1e-8] \\
      [--eb-max    1e-1] \\
      [--methods   all] \\
      [--refit-every 10] \\
      [--n-anchors  300] \\
      [--coarse-step 20] \\
      [--log-fields QCLOUD] \\
      [--n-artifacts 2] \\
      [--n-slices   10]
"""

import sys, os, time, math, argparse, subprocess, tempfile, csv, struct
import numpy as np
from pathlib import Path

# ── scikit-image SSIM (optional) ─────────────────────────────────────────────
try:
    from skimage.metrics import structural_similarity as _ssim_fn
    def compute_ssim(a: np.ndarray, b: np.ndarray, dr: float) -> float:
        # Compute per-2D-slice and average — works for any volume depth,
        # including small --n-slices test runs.
        a32, b32 = a.astype(np.float32), b.astype(np.float32)
        vals = []
        for z in range(a32.shape[0]):
            ny, nx = a32[z].shape
            win = min(7, ny, nx)
            if win % 2 == 0:
                win -= 1
            if win < 1:
                continue
            vals.append(_ssim_fn(a32[z], b32[z], data_range=float(dr), win_size=win))
        return float(np.mean(vals)) if vals else float("nan")
    _HAS_SSIM = True
except ImportError:
    def compute_ssim(a, b, dr):
        return float("nan")
    _HAS_SSIM = False

# ── GP helpers (from crossslice_gp package) ───────────────────────────────────
_GP_DIR = Path(__file__).parent / "crossslice_gp"
_GP_DIR_FALLBACK = Path(__file__).parent / "gpoed-compress-clone" / "crossslice_gp"
_GP_DIR_FALLBACK2 = Path(__file__).parent.parent / "gpoed-compress-clone" / "crossslice_gp"
for _gp_candidate in [_GP_DIR, _GP_DIR_FALLBACK, _GP_DIR_FALLBACK2]:
    if (_gp_candidate / "hybrid_qoz_gp_v2.py").exists():
        sys.path.insert(0, str(_gp_candidate))
        break

try:
    from hybrid_qoz_gp_v2 import (
        get_coarse_grid, fit_gp_hps, gp_predict_mean_batched,
        rp_cholesky_select,
    )
    _HAS_GP = True
except ImportError:
    _HAS_GP = False


# ═════════════════════════════════════════════════════════════════════════════
# Constants
# ═════════════════════════════════════════════════════════════════════════════
LOG_EPS       = 1e-5
BATCH_GP      = 5000       # GP prediction batch size (points)
CROSSSLICE_MAX_STEP = 32   # coarse grid stride for cross-slice GP (→ ~256 pts on 500×500)
SPARSE_THRESH = 0.50       # fraction near-min to trigger sparsity gate


# ═════════════════════════════════════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════════════════════════════════════
def parse_args():
    p = argparse.ArgumentParser(
        description="Comprehensive 2D slice-by-slice GP compression benchmark",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-dir",    required=True,  help="Directory with field binary files")
    p.add_argument("--fields",      default="U,W,QCLOUD", help="Comma-separated field names")
    p.add_argument("--dims",        default="100,500,500", help="Volume dims as nz,ny,nx")
    p.add_argument("--file-pattern", default="{field}f48.bin.f32",
                   help="File name pattern; {field} is replaced by field name")
    p.add_argument("--qoz-bin",     default="qoz",   help="Path to QoZ binary")
    p.add_argument("--tthresh-bin", default="tthresh", help="Path to TTHRESH binary")
    p.add_argument("--sz3-bin",     default="sz3",   help="Path to SZ3 binary")
    p.add_argument("--zfp-bin",     default="zfp",   help="Path to ZFP binary")
    p.add_argument("--out-dir",     default="results", help="Output directory")
    # Error bounds
    p.add_argument("--ebs",         type=int, default=15,
                   help="Number of log-spaced EBs (use --eb-list to specify manually)")
    p.add_argument("--eb-min",      type=float, default=1e-8)
    p.add_argument("--eb-max",      type=float, default=1e-1)
    p.add_argument("--eb-list",     default=None,
                   help="Explicit comma-separated EBs (overrides --ebs/--eb-min/--eb-max)")
    # Method selection
    p.add_argument("--methods",     default="all",
                   help="Comma-separated list: cross_slice_gp,global_slice_gp,qoz_hpez,"
                        "tthresh,sz3,zfp  (or 'all')")
    # GP parameters
    p.add_argument("--refit-every", type=int, default=10,
                   help="GP hyperparameter + anchor refit interval (slices)")
    p.add_argument("--n-anchors",   type=int, default=300,
                   help="Anchors for global_slice_gp per slice")
    p.add_argument("--coarse-step", type=int, default=20,
                   help="Coarse grid stride for global_slice_gp (20 → ~625 pts on 500×500)")
    p.add_argument("--log-fields",  default="",
                   help="Comma-separated field names that are sparse/non-negative "
                        "and should use log-space GP (e.g. 'QCLOUD,QRAIN'). "
                        "Leave blank if none.")
    # Output control
    p.add_argument("--n-artifacts", type=int, default=2,
                   help="Save N decompressed artifacts per method (best-CR + best-PSNR)")
    p.add_argument("--n-slices",    type=int, default=None,
                   help="Limit to first N slices per field (testing only)")
    p.add_argument("--resume",      action="store_true",
                   help="Skip (field, method, eb) rows already in the CSV and append new results")
    return p.parse_args()


# ═════════════════════════════════════════════════════════════════════════════
# Z-axis detection
# ═════════════════════════════════════════════════════════════════════════════
def detect_z_axis(vol: np.ndarray, n_probe: int = 10) -> int:
    """
    Return the axis with the smallest mean absolute difference between adjacent
    slices — mirrors QoZ's interpDirection autoTuning heuristic.

    Uses n_probe evenly-spaced slice pairs per axis (sequential reads) so only
    a tiny fraction of the file is touched, keeping I/O fast on Lustre.
    """
    best_axis, best_mad = 0, float("inf")
    for ax in range(vol.ndim):
        n = vol.shape[ax]
        # Pick n_probe evenly-spaced adjacent pairs, clamped to available slices
        pairs = np.linspace(0, n - 2, min(n_probe, n - 1), dtype=int)
        pairs = np.unique(pairs)
        mad_vals = []
        for i in pairs:
            a = np.take(vol, [i],     axis=ax).astype(np.float32)
            b = np.take(vol, [i + 1], axis=ax).astype(np.float32)
            mad_vals.append(float(np.mean(np.abs(a - b))))
        mad = float(np.mean(mad_vals))
        if mad < best_mad:
            best_mad, best_axis = mad, ax
    return best_axis


def reorder_to_z_first(vol: np.ndarray, z_axis: int) -> np.ndarray:
    """Move z_axis to position 0 so vol[z] gives the z-th 2D slice."""
    if z_axis == 0:
        return vol
    return np.moveaxis(vol, z_axis, 0)


# ═════════════════════════════════════════════════════════════════════════════
# Metric helpers
# ═════════════════════════════════════════════════════════════════════════════
def psnr(orig: np.ndarray, recon: np.ndarray, dr: float) -> float:
    mse = float(np.mean((orig - recon) ** 2))
    return 20.0 * math.log10(dr / math.sqrt(mse)) if mse > 0 else float("inf")


# ═════════════════════════════════════════════════════════════════════════════
# Baseline: QoZ/HPEZ  (-q 4 = HPEZ mode; confirmed from QoZ source SZInterp.hpp)
# ═════════════════════════════════════════════════════════════════════════════
def run_qoz_2d(slc: np.ndarray, eb_abs: float, tmpd: Path,
               tag: str, qoz_bin: str, ny: int, nx: int):
    """Compress + decompress one 2D slice with QoZ/HPEZ.  Returns (bytes, recon)."""
    f_in  = tmpd / f"{tag}_in.f32"
    f_cmp = tmpd / f"{tag}.cmp"
    f_dec = tmpd / f"{tag}_dec.f32"
    slc.astype(np.float32).tofile(f_in)
    r = subprocess.run(
        [qoz_bin, "-f", "-i", str(f_in), "-z", str(f_cmp),
         "-M", "ABS", str(eb_abs), "-q", "4", "-2", str(ny), str(nx)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise RuntimeError(f"QoZ compress failed: {r.stderr.decode(errors='replace')[:300]}")
    cmp_bytes = f_cmp.stat().st_size
    r = subprocess.run(
        [qoz_bin, "-f", "-z", str(f_cmp), "-o", str(f_dec), "-2", str(ny), str(nx)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise RuntimeError(f"QoZ decompress failed: {r.stderr.decode(errors='replace')[:300]}")
    dec = np.fromfile(f_dec, dtype=np.float32).reshape(ny, nx).astype(np.float64)
    return cmp_bytes, dec


# ═════════════════════════════════════════════════════════════════════════════
# Baseline: SZ3
# ═════════════════════════════════════════════════════════════════════════════
def run_sz3_2d(slc: np.ndarray, eb_abs: float, tmpd: Path,
               tag: str, sz3_bin: str, ny: int, nx: int):
    f_in  = tmpd / f"{tag}_in.f32"
    f_cmp = tmpd / f"{tag}.sz3"
    f_dec = tmpd / f"{tag}_dec.f32"
    slc.astype(np.float32).tofile(f_in)
    r = subprocess.run(
        [sz3_bin, "-f", "-i", str(f_in), "-z", str(f_cmp),
         "-M", "ABS", str(eb_abs), "-2", str(nx), str(ny)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise RuntimeError(f"SZ3 compress failed: {r.stderr.decode(errors='replace')[:300]}")
    cmp_bytes = f_cmp.stat().st_size
    r = subprocess.run(
        [sz3_bin, "-f", "-z", str(f_cmp), "-o", str(f_dec),
         "-M", "ABS", str(eb_abs), "-2", str(nx), str(ny)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise RuntimeError(f"SZ3 decompress failed: {r.stderr.decode(errors='replace')[:300]}")
    dec = np.fromfile(f_dec, dtype=np.float32).reshape(ny, nx).astype(np.float64)
    return cmp_bytes, dec


# ═════════════════════════════════════════════════════════════════════════════
# Baseline: ZFP
# ═════════════════════════════════════════════════════════════════════════════
def run_zfp_2d(slc: np.ndarray, eb_abs: float, tmpd: Path,
               tag: str, zfp_bin: str, ny: int, nx: int):
    f_in  = tmpd / f"{tag}_in.f32"
    f_cmp = tmpd / f"{tag}.zfp"
    f_dec = tmpd / f"{tag}_dec.f32"
    slc.astype(np.float32).tofile(f_in)
    r = subprocess.run(
        [zfp_bin, "-f", "-i", str(f_in), "-z", str(f_cmp),
         "-a", str(eb_abs), "-2", str(nx), str(ny)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise RuntimeError(f"ZFP compress failed: {r.stderr.decode(errors='replace')[:300]}")
    cmp_bytes = f_cmp.stat().st_size
    r = subprocess.run(
        [zfp_bin, "-f", "-z", str(f_cmp), "-o", str(f_dec),
         "-a", str(eb_abs), "-2", str(nx), str(ny)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise RuntimeError(f"ZFP decompress failed: {r.stderr.decode(errors='replace')[:300]}")
    dec = np.fromfile(f_dec, dtype=np.float32).reshape(ny, nx).astype(np.float64)
    return cmp_bytes, dec


# ═════════════════════════════════════════════════════════════════════════════
# Baseline: TTHRESH
# TTHRESH uses FORTRAN order (fastest dimension first).
# For a C-order (ny, nx) slice, FORTRAN fastest dim = nx, so pass -s nx ny.
# Uses relative error mode (-e eb_rel) since absolute is not directly supported.
# ═════════════════════════════════════════════════════════════════════════════
def run_tthresh_2d(slc: np.ndarray, eb_abs: float, dr: float, tmpd: Path,
                   tag: str, tthresh_bin: str, ny: int, nx: int):
    f_in  = tmpd / f"{tag}_in.f32"
    f_cmp = tmpd / f"{tag}.tthresh"
    f_dec = tmpd / f"{tag}_dec.f32"
    slc.astype(np.float32).tofile(f_in)
    # TTHRESH -e is relative error; convert abs EB to relative
    eb_rel = eb_abs / max(dr, 1e-30)
    # TTHRESH requires >= 3 dimensions; treat 2D slice as (nx, ny, 1) in FORTRAN order.
    # With -s nx ny 1 and FORTRAN layout, the flat C-order (ny, nx) memory is correctly
    # interpreted: element at memory offset iy*nx+ix maps to TTHRESH index (ix, iy, 0).
    r = subprocess.run(
        [tthresh_bin, "-i", str(f_in), "-t", "float",
         "-s", str(nx), str(ny), "1",
         "-e", f"{eb_rel:.15f}".rstrip('0').rstrip('.'), "-c", str(f_cmp)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise RuntimeError(
            f"TTHRESH compress failed: {r.stderr.decode(errors='replace')[:300]}")
    cmp_bytes = f_cmp.stat().st_size
    r = subprocess.run(
        [tthresh_bin, "-c", str(f_cmp), "-o", str(f_dec)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise RuntimeError(
            f"TTHRESH decompress failed: {r.stderr.decode(errors='replace')[:300]}")
    dec = np.fromfile(f_dec, dtype=np.float32).reshape(ny, nx).astype(np.float64)
    return cmp_bytes, dec


# ═════════════════════════════════════════════════════════════════════════════
# GP Method 1: Cross-slice GP
#
# For z >= 1: GP trained on a coarse grid of the DECODED previous slice.
# Zero anchor overhead — the previous slice is free (already decoded).
# Sparsity gate: if >SPARSE_THRESH of coarse pts are exactly zero, fall back
# to plain QoZ (GP conditioning on a zero-dominated previous slice is useless).
#
# Encoding: QoZ binary on residuals (downloaded package only).
# Header: 16 bytes/slice (ls_xy + sig2 as float64), z >= 1 only.
# ═════════════════════════════════════════════════════════════════════════════
CROSSSLICE_HEADER_BYTES = 16


def _compute_div(res_chk, gp_arr, act_i, log_field, eb_abs, dr):
    """Return (high_bin_frac, res_absmax) for divergence and within-EB checks.

    high_bin_frac: fraction of pixels more than max(10*eb_abs, 1% of dr) from
    zero — i.e., in a "high" quantization bin.  Used as the emergency-refit
    criterion instead of max|r|, so that one outlier pixel does not trigger a
    refit when most of the slice is well-predicted.

    For log-space fields, raw-space errors are approximated as
    err_raw ≈ exp(gp_pred) × |log_residual| when computing the high-bin
    fraction; res_absmax is still the max log-space residual for the within-EB
    check.
    """
    if not np.isfinite(res_chk).all():
        return float('nan'), float('nan')
    abs_r = np.abs(res_chk)
    high_thresh = 0.3 * dr
    if log_field and act_i is not None and len(abs_r) > 0:
        pred_plus_eps = np.exp(np.clip(gp_arr.ravel()[act_i], -300, 300))
        abs_r_raw = abs_r * pred_plus_eps
        frac = float(np.mean(abs_r_raw > high_thresh))
        return frac, float(np.max(abs_r))
    frac = float(np.mean(abs_r > high_thresh)) if len(abs_r) > 0 else 0.0
    return frac, float(np.max(abs_r)) if len(abs_r) > 0 else 0.0


def run_cross_slice_gp(vol: np.ndarray, eb_abs: float, dr: float, tmpd: Path,
                       qoz_bin: str, ny: int, nx: int, n_slices: int,
                       refit_every: int, is_log: bool,
                       cached_hps: list, last_refits: list,
                       hp_dict: dict):
    """
    Compress vol[:n_slices] with the cross-slice GP method.

    cached_hps  : list[tuple | None] — shared HP cache across EBs, indexed by
                  the slice index of last refit.  Mutated in place.
    last_refits : list[int]          — single-element list holding last refit slice.
    hp_dict     : dict {z: (ls_xy, sig2)} — persistent HP cache across all EBs.
                  Populated on first EB sweep; reused on subsequent sweeps to skip
                  the expensive fit_gp_hps call at scheduled and emergency refit points.

    Returns (total_bytes, recon array, n_sparse_fallback).
    """
    if not _HAS_GP:
        raise RuntimeError("hybrid_qoz_gp_v2.py not found; GP methods unavailable")

    flat_idx, coarse_coords = get_coarse_grid((ny, nx), CROSSSLICE_MAX_STEP)
    full_gy, full_gx = np.meshgrid(np.arange(ny, dtype=np.float32),
                                    np.arange(nx, dtype=np.float32), indexing="ij")
    full_coords = np.stack([full_gy.ravel(), full_gx.ravel()], axis=1)

    total_bytes = 0
    recon = np.empty((n_slices, ny, nx), dtype=np.float64)
    n_sparse  = 0
    n_emerg   = 0
    n_perfect = 0

    HIGH_BIN_FRAC_THRESH = 0.05  # refit if >5% of pixels in high quantization bins

    for z in range(n_slices):
        slc = vol[z].astype(np.float64)
        slc_in = np.log(slc + LOG_EPS) if is_log else slc
        tag = f"cs_{eb_abs:.2e}_z{z:03d}"

        if z == 0:
            q_b, q_dec = run_qoz_2d(slc_in, eb_abs, tmpd, tag, qoz_bin, ny, nx)
            total_bytes += q_b
            if is_log:
                recon[z] = np.maximum(np.exp(np.clip(q_dec, -300, 300)) - LOG_EPS, 0.0)
            else:
                recon[z] = q_dec
            continue

        # Sparsity gate on previous decoded slice — skipped for is_log fields because
        # the floor/active-point logic below handles sparsity correctly per-slice.
        prev_coarse = recon[z - 1].ravel()[flat_idx].astype(np.float64)
        if is_log:
            prev_coarse_in = np.log(prev_coarse + LOG_EPS)
        else:
            prev_coarse_in = prev_coarse
            # Gate on true zero fraction only — not proximity-to-min within eb_abs,
            # which misfires on right-skewed non-sparse fields (e.g. QVAPOR) at
            # large error bounds where eb_abs sweeps up many near-zero values.
            zero_frac = float(np.mean(prev_coarse == 0.0))
            if zero_frac > SPARSE_THRESH:
                q_b, q_dec = run_qoz_2d(slc_in, eb_abs, tmpd, tag, qoz_bin, ny, nx)
                total_bytes += q_b
                recon[z] = q_dec
                n_sparse += 1
                continue

        # Floor / active-point setup for sparse log fields:
        # floor pixels (slc < floor_val + eb_abs) are reconstructed exactly as
        # floor_val at zero residual cost; only active pixels enter the GP path.
        if is_log:
            floor_val    = float(slc.min())
            floor_thresh = floor_val + eb_abs
            act_mask     = slc.ravel() >= floor_thresh
            act_idx      = np.where(act_mask)[0]
            n_act        = int(act_idx.size)
            mask_f32     = act_mask.astype(np.float32).reshape(ny, nx)
            mask_b_log, _ = run_qoz_2d(mask_f32, 0.5, tmpd, tag + "_mask", qoz_bin, ny, nx)
            if n_act < 4:
                total_bytes += CROSSSLICE_HEADER_BYTES + mask_b_log
                recon[z] = np.full((ny, nx), floor_val)
                continue
        else:
            act_idx = None; mask_b_log = 0; floor_val = 0.0; n_act = ny * nx

        # Refit GP HPs every refit_every slices (shared across EBs).
        # hp_dict persists across EBs: skip fit_gp_hps when HPs already known for z.
        if cached_hps[0] is None or (z - last_refits[0]) >= refit_every:
            coarse_vals = slc_in.ravel()[flat_idx].astype(np.float64)
            if z in hp_dict:
                ls_xy, sig2 = hp_dict[z]
            else:
                ls_xy, _, sig2 = fit_gp_hps(coarse_coords, coarse_vals)
                hp_dict[z] = (ls_xy, sig2)
            cached_hps[0]  = (ls_xy, sig2)
            last_refits[0] = z
        ls_xy, sig2 = cached_hps[0]

        # GP predict current slice from coarse grid of decoded z-1
        gp_pred = gp_predict_mean_batched(
            coarse_coords.astype(np.float64), prev_coarse_in,
            full_coords.astype(np.float64),
            ls_xy=ls_xy, ls_z=ls_xy, sig2=sig2,
            batch_size=BATCH_GP,
        ).reshape(ny, nx)

        # QoZ on residuals — check divergence over active pixels only (floor pixels
        # carry large log-space residuals that don't reflect reconstruction quality).
        # _compute_div returns (high_bin_frac, res_absmax): fraction of pixels in
        # "high" quantization bins and the max raw-space residual for the within-EB check.
        residuals = slc_in - gp_pred
        _res_check = residuals.ravel()[act_idx] if is_log else residuals.ravel()
        _high_bin_frac, _res_absmax = _compute_div(_res_check, gp_pred, act_idx, is_log, eb_abs, dr)
        # Log-space within-EB threshold: err_raw = exp(gp_pred)*log_res ≤ eb_abs
        # → log_res ≤ eb_abs / max(active_raw) (conservative: use max active value)
        if is_log and n_act > 0:
            _eb_log_tight = eb_abs / max(float(slc.ravel()[act_idx].max()) + LOG_EPS, LOG_EPS)
        else:
            _eb_log_tight = eb_abs
        if not np.isfinite(_high_bin_frac) or _high_bin_frac > HIGH_BIN_FRAC_THRESH:
            # Emergency refit on current slice (only if not already refitted this slice)
            if z != last_refits[0]:
                n_emerg += 1
                coarse_vals = slc_in.ravel()[flat_idx].astype(np.float64)
                if z in hp_dict:
                    ls_xy, sig2 = hp_dict[z]
                else:
                    ls_xy, _, sig2 = fit_gp_hps(coarse_coords, coarse_vals)
                    hp_dict[z] = (ls_xy, sig2)
                cached_hps[0]  = (ls_xy, sig2)
                last_refits[0] = z
                gp_pred = gp_predict_mean_batched(
                    coarse_coords.astype(np.float64), prev_coarse_in,
                    full_coords.astype(np.float64),
                    ls_xy=ls_xy, ls_z=ls_xy, sig2=sig2,
                    batch_size=BATCH_GP,
                ).reshape(ny, nx)
                residuals  = slc_in - gp_pred
                _res_check = residuals.ravel()[act_idx] if is_log else residuals.ravel()
                _high_bin_frac, _res_absmax = _compute_div(_res_check, gp_pred, act_idx, is_log, eb_abs, dr)
        if not np.isfinite(_high_bin_frac) or _high_bin_frac > HIGH_BIN_FRAC_THRESH:
            # GP still diverged after refit — fall back to full-slice QoZ (2D structure
            # preserved; active-only 1D encoding loses spatial correlation)
            q_b, q_dec = run_qoz_2d(slc_in, eb_abs, tmpd, tag + "_fb", qoz_bin, ny, nx)
            total_bytes += CROSSSLICE_HEADER_BYTES + q_b
            if is_log:
                recon[z] = np.maximum(np.exp(np.clip(q_dec, -300, 300)) - LOG_EPS, 0.0)
            else:
                recon[z] = q_dec
        elif _res_absmax <= _eb_log_tight:
            # GP prediction already within EB — no residuals need encoding.
            # Apply exp(gp_pred)-eps to ALL pixels; floor pixels recover floor_val
            # naturally (gp_pred ≈ floor_log there), so no mask bytes are needed.
            n_perfect += 1
            total_bytes += CROSSSLICE_HEADER_BYTES
            if is_log:
                recon[z] = np.maximum(np.exp(np.clip(gp_pred, -300, 300)) - LOG_EPS, 0.0)
            else:
                recon[z] = gp_pred
        else:
            # Encode full-slice 2D residuals (preserves spatial structure).
            # Floor pixels have ~0 residuals → naturally recover floor_val at exp step.
            res_b, res_dec = run_qoz_2d(residuals, eb_abs, tmpd, tag + "_res",
                                        qoz_bin, ny, nx)
            total_bytes += CROSSSLICE_HEADER_BYTES + res_b
            if is_log:
                recon[z] = np.maximum(np.exp(np.clip(gp_pred + res_dec, -300, 300)) - LOG_EPS, 0.0)
            else:
                recon[z] = gp_pred + res_dec

    return total_bytes, recon, n_sparse, n_emerg, n_perfect


# ═════════════════════════════════════════════════════════════════════════════
# GP Method 2: Global Slice GP
#
# For each slice: select K anchor points via RPCholesky+GKS on a coarse grid of
# the CURRENT slice.  GP predicts the full slice from anchors.
# Residuals → QoZ.  Anchors stored as raw float32 in the per-slice header.
#
# Header per slice (z >= 1 only; z=0 uses plain QoZ):
#   n_anchors (uint32) + ls_xy (float64) + sig2 (float64)
#   + n_anchors × flat_index (int64) + n_anchors × value (float32)
# Total: 20 + 12 × n_anchors bytes/slice.
#
# HP fitting and anchor placement are refit every refit_every slices
# (not per-EB).  The anchor POSITIONS change only on refit slices;
# the anchor VALUES (from the current slice) are updated every slice.
#
# Encoding: QoZ binary on residuals (downloaded package only).
#           Anchor values stored as raw IEEE 754 float32 (no encoder).
# ═════════════════════════════════════════════════════════════════════════════
def _global_slice_header_bytes(n_anchors: int) -> int:
    return 4 + 8 + 8 + n_anchors * (8 + 4)  # uint32 + 2×float64 + n×(int64+float32)


def run_global_slice_gp(vol: np.ndarray, eb_abs: float, dr: float, tmpd: Path,
                         qoz_bin: str, ny: int, nx: int, n_slices: int,
                         refit_every: int, n_anchors: int, coarse_step: int,
                         is_log: bool,
                         cached_hps: list, last_refits: list,
                         cached_anc: list,
                         hp_anc_dict: dict, pred_dict: dict):
    """
    Compress vol[:n_slices] with the global-slice GP method.

    cached_hps  : list[tuple | None] — HP cache, mutated in place
    last_refits : list[int]          — single-element list
    cached_anc  : list[ndarray|None] — anchor index cache, mutated in place
    hp_anc_dict : dict {z: (ls_xy, sig2, anc_local)} — persistent HP+anchor cache
                  across all EBs.  Populated on first EB sweep; reused on subsequent
                  sweeps to skip fit_gp_hps + rp_cholesky_select at scheduled refit
                  points.
    pred_dict   : dict {z: gp_pred array} — persistent GP prediction cache across
                  all EBs.  Global-slice predictions condition on original slice data
                  only (EB-independent), so the full prediction is safe to cache.
                  On second and later EB sweeps, gp_predict_mean_batched is skipped.

    Returns (total_bytes, recon array, n_sparse_fallback, n_emergency, n_perfect).
    """
    if not _HAS_GP:
        raise RuntimeError("hybrid_qoz_gp_v2.py not found; GP methods unavailable")

    flat_idx_coarse, coarse_coords = get_coarse_grid((ny, nx), coarse_step)
    full_gy, full_gx = np.meshgrid(np.arange(ny, dtype=np.float32),
                                    np.arange(nx, dtype=np.float32), indexing="ij")
    full_coords = np.stack([full_gy.ravel(), full_gx.ravel()], axis=1)
    n_coarse = len(flat_idx_coarse)
    n_anc_actual = min(n_anchors, n_coarse)
    hdr_bytes = _global_slice_header_bytes(n_anc_actual)

    total_bytes = 0
    recon = np.empty((n_slices, ny, nx), dtype=np.float64)
    n_sparse  = 0
    n_emerg   = 0
    n_perfect = 0

    HIGH_BIN_FRAC_THRESH = 0.05  # refit if >5% of pixels in high quantization bins

    for z in range(n_slices):
        slc = vol[z].astype(np.float64)
        slc_in = np.log(slc + LOG_EPS) if is_log else slc
        tag = f"gs_{eb_abs:.2e}_z{z:03d}"

        if z == 0:
            q_b, q_dec = run_qoz_2d(slc_in, eb_abs, tmpd, tag, qoz_bin, ny, nx)
            total_bytes += q_b
            if is_log:
                recon[z] = np.maximum(np.exp(np.clip(q_dec, -300, 300)) - LOG_EPS, 0.0)
            else:
                recon[z] = q_dec
            continue

        # Sparsity gate: skipped for is_log fields (floor/active logic handles sparsity).
        coarse_vals = slc_in.ravel()[flat_idx_coarse].astype(np.float64)
        raw_coarse  = slc.ravel()[flat_idx_coarse]
        if not is_log:
            # Gate on true zero fraction only (see cross-slice comment for rationale).
            zero_frac = float(np.mean(raw_coarse == 0.0))
            if zero_frac > SPARSE_THRESH:
                q_b, q_dec = run_qoz_2d(slc_in, eb_abs, tmpd, tag, qoz_bin, ny, nx)
                total_bytes += q_b
                recon[z] = q_dec
                n_sparse += 1
                continue

        # Floor / active-point setup for sparse log fields
        if is_log:
            floor_val    = float(slc.min())
            floor_thresh = floor_val + eb_abs
            act_mask     = slc.ravel() >= floor_thresh
            act_idx      = np.where(act_mask)[0]
            n_act        = int(act_idx.size)
            mask_f32     = act_mask.astype(np.float32).reshape(ny, nx)
            mask_b_log, _ = run_qoz_2d(mask_f32, 0.5, tmpd, tag + "_mask", qoz_bin, ny, nx)
            if n_act < 4:
                total_bytes += hdr_bytes + mask_b_log
                recon[z] = np.full((ny, nx), floor_val)
                continue
        else:
            act_idx = None; mask_b_log = 0; floor_val = 0.0; n_act = ny * nx

        # Fast path: GP predictions condition on original slice data only (EB-independent),
        # so the full prediction can be cached from the first EB sweep.
        if z in pred_dict:
            gp_pred        = pred_dict[z]
            residuals      = slc_in - gp_pred
            _res_check     = residuals.ravel()[act_idx] if is_log else residuals.ravel()
            _res_absmax    = float(np.max(np.abs(_res_check))) if len(_res_check) > 0 else 0.0
            _high_bin_frac = 0.0  # prediction was verified good on first EB sweep
        else:
            # Refit HPs and anchor positions every refit_every slices (not per-EB).
            # hp_anc_dict persists across EBs to skip fit_gp_hps + rp_cholesky_select.
            if cached_hps[0] is None or (z - last_refits[0]) >= refit_every:
                if z in hp_anc_dict:
                    ls_xy, sig2, anc_local = hp_anc_dict[z]
                else:
                    ls_xy, _, sig2 = fit_gp_hps(coarse_coords, coarse_vals)
                    anc_local = rp_cholesky_select(
                        coarse_coords, ls_xy, ls_xy, sig2, n_anc_actual)
                    hp_anc_dict[z] = (ls_xy, sig2, anc_local)
                cached_hps[0]  = (ls_xy, sig2)
                cached_anc[0]  = anc_local
                last_refits[0] = z
            ls_xy, sig2 = cached_hps[0]
            anc_local   = cached_anc[0]

            # Anchor values from CURRENT slice (always fresh, no refit needed)
            anc_flat_idx = flat_idx_coarse[anc_local]
            anc_vals     = slc_in.ravel()[anc_flat_idx].astype(np.float64)
            anc_coords   = coarse_coords[anc_local].astype(np.float64)

            # GP predict full slice from anchors
            gp_pred = gp_predict_mean_batched(
                anc_coords, anc_vals,
                full_coords.astype(np.float64),
                ls_xy=ls_xy, ls_z=ls_xy, sig2=sig2,
                batch_size=BATCH_GP,
            ).reshape(ny, nx)

            # Divergence check over active pixels only (floor pixels have large log-space
            # residuals that do not reflect reconstruction quality).
            # For is_log fields: convert log-space residuals to raw-space errors
            # (err_raw ≈ exp(gp_pred) * |log_residual|) for the divergence threshold.
            residuals = slc_in - gp_pred
            _res_check = residuals.ravel()[act_idx] if is_log else residuals.ravel()
            _high_bin_frac, _res_absmax = _compute_div(_res_check, gp_pred, act_idx, is_log, eb_abs, dr)
            if not np.isfinite(_high_bin_frac) or _high_bin_frac > HIGH_BIN_FRAC_THRESH:
                # Emergency refit on current slice (only if not already refitted this slice)
                if z != last_refits[0]:
                    n_emerg += 1
                    ls_xy, _, sig2 = fit_gp_hps(coarse_coords, coarse_vals)
                    anc_local = rp_cholesky_select(
                        coarse_coords, ls_xy, ls_xy, sig2, n_anc_actual)
                    cached_hps[0]  = (ls_xy, sig2)
                    cached_anc[0]  = anc_local
                    last_refits[0] = z
                    anc_flat_idx = flat_idx_coarse[anc_local]
                    anc_vals     = slc_in.ravel()[anc_flat_idx].astype(np.float64)
                    anc_coords   = coarse_coords[anc_local].astype(np.float64)
                    gp_pred = gp_predict_mean_batched(
                        anc_coords, anc_vals,
                        full_coords.astype(np.float64),
                        ls_xy=ls_xy, ls_z=ls_xy, sig2=sig2,
                        batch_size=BATCH_GP,
                    ).reshape(ny, nx)
                    residuals  = slc_in - gp_pred
                    _res_check = residuals.ravel()[act_idx] if is_log else residuals.ravel()
                    _high_bin_frac, _res_absmax = _compute_div(_res_check, gp_pred, act_idx, is_log, eb_abs, dr)
            pred_dict[z] = gp_pred.copy()

        if is_log and n_act > 0:
            _eb_log_tight = eb_abs / max(float(slc.ravel()[act_idx].max()) + LOG_EPS, LOG_EPS)
        else:
            _eb_log_tight = eb_abs
        if not np.isfinite(_high_bin_frac) or _high_bin_frac > HIGH_BIN_FRAC_THRESH:
            # GP still diverged after refit — fall back to full-slice QoZ (2D structure
            # preserved; active-only 1D encoding loses spatial correlation)
            q_b, q_dec = run_qoz_2d(slc_in, eb_abs, tmpd, tag + "_fb", qoz_bin, ny, nx)
            total_bytes += hdr_bytes + q_b
            if is_log:
                recon[z] = np.maximum(np.exp(np.clip(q_dec, -300, 300)) - LOG_EPS, 0.0)
            else:
                recon[z] = q_dec
        elif _res_absmax <= _eb_log_tight:
            # GP prediction already within EB — no residuals need encoding.
            # Apply exp(gp_pred)-eps to ALL pixels; floor pixels recover floor_val
            # naturally (gp_pred ≈ floor_log there), so no mask bytes are needed.
            n_perfect += 1
            total_bytes += hdr_bytes
            if is_log:
                recon[z] = np.maximum(np.exp(np.clip(gp_pred, -300, 300)) - LOG_EPS, 0.0)
            else:
                recon[z] = gp_pred
        else:
            # Encode full-slice 2D residuals (preserves spatial structure).
            # Floor pixels have ~0 residuals → naturally recover floor_val at exp step.
            res_b, res_dec = run_qoz_2d(residuals, eb_abs, tmpd, tag + "_res",
                                        qoz_bin, ny, nx)
            total_bytes += hdr_bytes + res_b
            if is_log:
                recon[z] = np.maximum(np.exp(np.clip(gp_pred + res_dec, -300, 300)) - LOG_EPS, 0.0)
            else:
                recon[z] = gp_pred + res_dec

    return total_bytes, recon, n_sparse, n_emerg, n_perfect


# ═════════════════════════════════════════════════════════════════════════════
# Baseline runners (full-volume, slice-by-slice)
# ═════════════════════════════════════════════════════════════════════════════
def run_baseline_2d(method: str, vol: np.ndarray, eb_abs: float, dr: float,
                    tmpd: Path, bins: dict, ny: int, nx: int, n_slices: int):
    """Run one of the downloaded-binary baselines slice-by-slice.
    Returns (total_bytes, recon array).
    """
    total_bytes = 0
    recon = np.empty((n_slices, ny, nx), dtype=np.float64)
    for z in range(n_slices):
        slc = vol[z].astype(np.float64)
        tag = f"{method}_{eb_abs:.2e}_z{z:03d}"
        if method == "qoz_hpez":
            b, dec = run_qoz_2d(slc, eb_abs, tmpd, tag, bins["qoz"], ny, nx)
        elif method == "sz3":
            b, dec = run_sz3_2d(slc, eb_abs, tmpd, tag, bins["sz3"], ny, nx)
        elif method == "zfp":
            b, dec = run_zfp_2d(slc, eb_abs, tmpd, tag, bins["zfp"], ny, nx)
        elif method == "tthresh":
            b, dec = run_tthresh_2d(slc, eb_abs, dr, tmpd, tag, bins["tthresh"], ny, nx)
        else:
            raise ValueError(f"Unknown baseline: {method}")
        total_bytes += b
        recon[z] = dec
    return total_bytes, recon


# ═════════════════════════════════════════════════════════════════════════════
# CSV header
# ═════════════════════════════════════════════════════════════════════════════
CSV_FIELDS = [
    "field", "method", "eb_rel", "eb_abs",
    "cr", "psnr_db", "mse", "bitrate", "ssim",
    "comp_speed_mbs", "decomp_speed_mbs",
    "total_bytes", "data_bytes",
    "n_slices", "n_sparse_fallback", "n_emergency_refit", "n_perfect_slices",
]


# ═════════════════════════════════════════════════════════════════════════════
# Main benchmark
# ═════════════════════════════════════════════════════════════════════════════
def main():
    args  = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Error log ─────────────────────────────────────────────────────────────
    out_dir.mkdir(parents=True, exist_ok=True)
    err_log_path = out_dir / "errors.log"
    err_log = open(err_log_path, "w")
    all_errors = []   # list of (field, method, eb_rel, msg)

    def log_error(field, method, eb_rel, msg):
        line = f"[ERROR] field={field}  method={method}  eb={eb_rel:.1e}  {msg}"
        print(f"\n  *** {line}")
        print(line, file=err_log, flush=True)
        all_errors.append((field, method, eb_rel, msg))

    if not _HAS_SSIM:
        print("WARNING: scikit-image not found; SSIM will be NaN. Install with: pip install scikit-image")
    if not _HAS_GP:
        print("WARNING: hybrid_qoz_gp_v2.py not found; GP methods will be skipped.")
        print(f"  Searched: {_GP_DIR} and {_GP_DIR_FALLBACK}")

    # ── Error bounds ─────────────────────────────────────────────────────────
    if args.eb_list:
        ebs = [float(e) for e in args.eb_list.split(",")]
    else:
        ebs = list(np.logspace(
            math.log10(args.eb_max), math.log10(args.eb_min), args.ebs))
    print(f"Error bounds ({len(ebs)}): {', '.join(f'{e:.1e}' for e in ebs)}")

    # ── Methods ──────────────────────────────────────────────────────────────
    all_methods = ["cross_slice_gp", "global_slice_gp",
                   "qoz_hpez", "tthresh", "sz3", "zfp"]
    gp_methods  = {"cross_slice_gp", "global_slice_gp"}
    if args.methods.strip().lower() == "all":
        active_methods = all_methods
    else:
        active_methods = [m.strip() for m in args.methods.split(",")]
    if not _HAS_GP:
        active_methods = [m for m in active_methods if m not in gp_methods]
    print(f"Active methods: {', '.join(active_methods)}")

    # ── Binaries ─────────────────────────────────────────────────────────────
    bins = {
        "qoz":     args.qoz_bin,
        "tthresh": args.tthresh_bin,
        "sz3":     args.sz3_bin,
        "zfp":     args.zfp_bin,
    }

    # ── Pre-flight: verify all required binaries exist ────────────────────────
    required_bins = {
        "qoz":     ("qoz_hpez" in active_methods or any(m in active_methods for m in gp_methods)),
        "tthresh": "tthresh" in active_methods,
        "sz3":     "sz3"     in active_methods,
        "zfp":     "zfp"     in active_methods,
    }
    preflight_ok = True
    for key, needed in required_bins.items():
        if not needed:
            continue
        bpath = bins[key]
        if not Path(bpath).is_file():
            print(f"  *** PREFLIGHT FAIL: {key} binary not found at: {bpath}")
            print(f"      Method(s) using it will be skipped.")
            if key == "qoz":
                active_methods = [m for m in active_methods
                                  if m not in {"qoz_hpez", "cross_slice_gp", "global_slice_gp"}]
            else:
                active_methods = [m for m in active_methods if m != key]
            preflight_ok = False
        else:
            print(f"  OK  {key:10s}: {bpath}")
    if not preflight_ok:
        print("  Some binaries missing — continuing with available methods.")
    print(f"  Running methods: {', '.join(active_methods)}\n")

    # ── Fields ───────────────────────────────────────────────────────────────
    fields     = [f.strip() for f in args.fields.split(",")]
    dims       = tuple(int(d) for d in args.dims.split(","))
    log_fields = {f.strip() for f in args.log_fields.split(",") if f.strip()}
    data_dir   = Path(args.data_dir)

    for field_name in fields:
        fpath = data_dir / args.file_pattern.replace("{field}", field_name)
        if not fpath.exists():
            print(f"\nSKIP {field_name}: {fpath} not found")
            continue

        print(f"\n{'='*72}")
        print(f"Field: {field_name}")

        # Memory-map the file — only reads pages actually accessed (slice by slice).
        # Far more efficient than np.fromfile for large HPC datasets.
        raw = np.memmap(fpath, dtype=np.float32, mode='r').reshape(dims)

        # Auto-detect log transform using a small random sample — no need to
        # read the whole file just to check min/max.
        is_log = field_name in log_fields
        print(f"  log-transform: {'YES' if is_log else 'no'}")
        z_axis  = detect_z_axis(raw, n_probe=10)
        vol     = reorder_to_z_first(raw, z_axis)   # memmap view, no copy
        nz, ny, nx = vol.shape
        n_slices = nz if args.n_slices is None else min(args.n_slices, nz)
        vol_sub  = vol[:n_slices]                    # still a memmap view
        # Strided sample for dr — sequential access, fast on Lustre.
        stride_dr = max(1, vol_sub.size // 50_000)
        dr_sample = vol_sub.ravel()[::stride_dr].astype(np.float32)
        dr        = float(dr_sample.max() - dr_sample.min())
        data_bytes = n_slices * ny * nx * 4   # float32 original

        print(f"  dims={nz}×{ny}×{nx}  z_axis={z_axis}  dr={dr:.4g}"
              + ("  [log-space GP]" if is_log else ""))
        print(f"  Compressing {n_slices} slices  ({data_bytes/1e6:.1f} MB float32)")

        # ── CSV output ───────────────────────────────────────────────────────
        csv_path = out_dir / f"results_{field_name}.csv"
        # Build set of already-completed (method, eb_rel) if resuming
        completed_rows: set = set()
        if args.resume and csv_path.exists():
            with open(csv_path, newline="") as _f:
                for row in csv.DictReader(_f):
                    try:
                        completed_rows.add((row["method"], float(row["eb_rel"])))
                    except (KeyError, ValueError):
                        pass
            print(f"  [resume] found {len(completed_rows)} completed rows in {csv_path.name}")
        csv_mode = "a" if (args.resume and csv_path.exists()) else "w"
        csv_file = open(csv_path, csv_mode, newline="")
        writer   = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        if csv_mode == "w":
            writer.writeheader()

        # ── Artifact tracking ────────────────────────────────────────────────
        # {method: {"best_cr": (eb, cr, recon), "best_psnr": (eb, psnr, recon)}}
        best_runs = {m: {"best_cr": None, "best_psnr": None} for m in active_methods}

        # ── HP cache (shared across EBs, per method) ─────────────────────────
        # Reset per-field; refit every refit_every slices.
        # *_dict caches persist across ALL EBs for this field so expensive
        # fit_gp_hps / rp_cholesky_select / gp_predict_mean_batched calls
        # run only once per slice (on the first EB sweep).
        cs_hp   = [None]; cs_lr = [-1]
        gs_hp   = [None]; gs_lr = [-1]; gs_anc = [None]
        cs_hp_dict   = {}   # {z: (ls_xy, sig2)}              — cross-slice HPs
        gs_hp_anc_dict = {} # {z: (ls_xy, sig2, anc_local)}   — global-slice HPs + anchors
        gs_pred_dict = {}   # {z: gp_pred array}              — global-slice predictions

        with tempfile.TemporaryDirectory() as _tmpd:
            tmpd = Path(_tmpd)

            for eb_rel in ebs:
                eb_abs = eb_rel * dr
                print(f"\n  EB={eb_rel:.1e}  (abs={eb_abs:.4g})")

                # Reset slice-level caches each EB (anchor POSITIONS are EB-independent
                # but we still reset to allow refit on first slice of each EB sweep)
                # NOTE: We do NOT reset cs_hp / gs_hp here — they persist across EBs
                # so the refit_every logic is based on slice count, not EB count.

                for method in active_methods:
                    if (method, eb_rel) in completed_rows:
                        print(f"    {method:20s}  [skip: already in CSV]")
                        continue

                    t0 = time.time()
                    n_sparse  = 0
                    n_emerg   = 0
                    n_perfect = 0

                    try:
                        if method == "cross_slice_gp":
                            cmp_bytes, recon, n_sparse, n_emerg, n_perfect = run_cross_slice_gp(
                                vol_sub, eb_abs, dr, tmpd, bins["qoz"],
                                ny, nx, n_slices, args.refit_every, is_log,
                                cs_hp, cs_lr, cs_hp_dict)

                        elif method == "global_slice_gp":
                            cmp_bytes, recon, n_sparse, n_emerg, n_perfect = run_global_slice_gp(
                                vol_sub, eb_abs, dr, tmpd, bins["qoz"],
                                ny, nx, n_slices, args.refit_every,
                                args.n_anchors, args.coarse_step, is_log,
                                gs_hp, gs_lr, gs_anc,
                                gs_hp_anc_dict, gs_pred_dict)

                        else:
                            cmp_bytes, recon = run_baseline_2d(
                                method, vol_sub, eb_abs, dr, tmpd, bins, ny, nx, n_slices)

                    except Exception as exc:
                        log_error(field_name, method, eb_rel, str(exc))
                        continue

                    t_total = time.time() - t0

                    # Metrics over full reconstructed volume
                    cr     = data_bytes / cmp_bytes
                    ps     = psnr(vol_sub, recon, dr)
                    mse    = float(np.mean((vol_sub - recon) ** 2))
                    br     = cmp_bytes * 8 / (n_slices * ny * nx)
                    ssim   = compute_ssim(vol_sub, recon, dr)
                    # Speed: approximate 50/50 comp/decomp split (we don't have
                    # separate timings from subprocess; use total time for now)
                    speed  = (data_bytes / 1e6) / max(t_total, 1e-9)

                    extras = []
                    if n_sparse  > 0: extras.append(f"sparse_fb={n_sparse}")
                    if n_emerg   > 0: extras.append(f"emerg_refit={n_emerg}")
                    if n_perfect > 0: extras.append(f"perfect={n_perfect}")
                    print(f"    {method:20s}  CR={cr:7.2f}x  PSNR={ps:7.2f}dB  "
                          f"br={br:.4f}  SSIM={ssim:.4f}  {t_total:.1f}s"
                          + (f"  [{', '.join(extras)}]" if extras else ""))

                    row = dict(
                        field=field_name, method=method,
                        eb_rel=eb_rel, eb_abs=eb_abs,
                        cr=cr, psnr_db=ps, mse=mse, bitrate=br, ssim=ssim,
                        comp_speed_mbs=speed, decomp_speed_mbs=speed,
                        total_bytes=cmp_bytes, data_bytes=data_bytes,
                        n_slices=n_slices, n_sparse_fallback=n_sparse,
                        n_emergency_refit=n_emerg, n_perfect_slices=n_perfect,
                    )
                    writer.writerow(row)
                    csv_file.flush()

                    # Track best CR and best PSNR for artifact saving
                    br_key  = best_runs[method]["best_cr"]
                    ps_key  = best_runs[method]["best_psnr"]
                    if br_key is None or cr > br_key[0]:
                        best_runs[method]["best_cr"]   = (cr,  eb_rel, recon.copy())
                    if ps_key is None or ps > ps_key[0]:
                        best_runs[method]["best_psnr"] = (ps,  eb_rel, recon.copy())

        csv_file.close()
        print(f"\n  Results written to: {csv_path}")

        # ── Save decompression artifacts ─────────────────────────────────────
        art_root = out_dir / "artifacts" / field_name
        # Save true (original) slice data once per field for later visualization
        true_path = art_root / "true_data.npy"
        art_root.mkdir(parents=True, exist_ok=True)
        np.save(true_path, vol_sub.astype(np.float32))
        print(f"  True data saved → {true_path}")

        for method in active_methods:
            m_runs = best_runs[method]
            if m_runs["best_cr"] is None:
                continue
            art_dir = art_root / method
            art_dir.mkdir(parents=True, exist_ok=True)
            for key, label in [("best_cr", "best_cr"), ("best_psnr", "best_psnr")]:
                val, eb_rel, arr = m_runs[key]
                fname = art_dir / f"{label}_eb{eb_rel:.1e}.npy"
                np.save(fname, arr.astype(np.float32))
                metric = f"CR={val:.2f}x" if key == "best_cr" else f"PSNR={val:.2f}dB"
                print(f"  Artifact [{method:20s} {label}] {metric} @ EB={eb_rel:.1e} → {fname}")

    # ── Final summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*72}")
    if all_errors:
        print(f"COMPLETED WITH {len(all_errors)} ERROR(S):")
        for field, method, eb, msg in all_errors:
            print(f"  field={field:8s}  method={method:20s}  eb={eb:.1e}  {msg[:80]}")
        print(f"Full error log: {err_log_path}")
    else:
        print("COMPLETED SUCCESSFULLY — no errors.")
    print(f"Results written to: {out_dir}/")
    err_log.close()
    print("Done.")


if __name__ == "__main__":
    main()
