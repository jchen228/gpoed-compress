#!/usr/bin/env python3
"""
benchmark_2d_gp_global.py  —  v17
Global GP prediction per 2D slice vs. QoZ 2D baseline.

All fields: SE kernel + downloaded predict_gp.
Three mean variants on ALL fields: const, poly, block.
  const — zero-trend GP (mean = slice mean, unchanged)
  poly  — degree-2 polynomial mean m(y,x) = Σ aᵢ basis; 6×float64=48 B/slice stored
  block — 50×50 block-averaged mean, bilinearly interpolated; 100×float32=400 B/slice stored
predict_gp called on DETRENDED anchor values (mean_val=0 for poly/block), mean added back after.
Encoding: sz_quantize_encode (downloaded, unchanged) for sparse; QoZ 2D subprocess for dense.
"""

import sys, os, time, tempfile, math, subprocess, argparse
import numpy as np
from pathlib import Path
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist as _cdist
from scipy.interpolate import RegularGridInterpolator

# sz_entropy, anchor_select, gp_predict must be in the same directory as this script.
sys.path.insert(0, str(Path(__file__).parent))
from sz_entropy    import quantize_encode as sz_quantize_encode
from anchor_select import select_anchors
from gp_predict    import predict_gp, DEVICE

# ── Paths — set via CLI args or environment variables ────────────────────────
def _parse_args():
    p = argparse.ArgumentParser(description='Global GP 2D benchmark (v17)')
    p.add_argument('--qoz_bin',   default=os.environ.get('QOZ_BIN',   'qoz'),
                   help='Path to QoZ binary (default: $QOZ_BIN or "qoz" on PATH)')
    p.add_argument('--data_dir',  default=os.environ.get('DATA_DIR',  './data/100x500x500'),
                   help='Directory containing <FIELD>f48.bin.f32 files')
    p.add_argument('--cache_dir', default=os.environ.get('CACHE_DIR', './hp_cache'),
                   help='Directory for hyperparameter cache .npy files')
    return p.parse_args()

_args     = _parse_args()
QOZ_BIN   = _args.qoz_bin
DATA_DIR  = Path(_args.data_dir)
CACHE_DIR = Path(_args.cache_dir)

DIMS    = (100, 500, 500)
EBS     = [1e-2, 1e-3, 1e-4]
LOG_EPS = 1e-5

FIELDS = [
    ('U',      'smooth'),
    ('W',      'turbulent'),
    ('QCLOUD', 'sparse'),
]

K_MIN           = 50
K_MAX           = 5000   # SE kernel cap (dense fields)
K_MAX_MATERN    = 5000   # Matérn-1/2 cap (sparse fields)
MATERN_RANK_TOL = 1e-6   # Cholesky diagonal threshold for rank-capping
MLE_SUBSAMPLE   = 500
PRED_BATCH      = 10000  # SE prediction batch
PRED_BATCH_MAT  = 5000   # Matérn prediction batch (K_sa is larger per point)
SLICE_START     = 45
SLICE_END       = 55
HP_BYTES        = 8      # ell: float32 + sig2: float32

SPARSE_FRAC_THRESH = 0.30
SPARSE_RANGE_PCT   = 0.02


# ── Sparse-field detector ────────────────────────────────────────────────────

def detect_sparse(slc: np.ndarray) -> bool:
    flat = slc.ravel().astype(np.float64)
    dr   = float(np.ptp(flat))
    if dr < 1e-12:
        return False
    frac = float(np.mean(flat < float(flat.min()) + SPARSE_RANGE_PCT * dr))
    return frac > SPARSE_FRAC_THRESH


# ── Matérn-1/2 kernel ────────────────────────────────────────────────────────

def _build_matern12(X1: np.ndarray, X2: np.ndarray, ell: float, sig2: float) -> np.ndarray:
    """k(r) = σ² exp(−r/ℓ); X1/X2 are (n,2) or (m,2) in pixel coords."""
    r = _cdist(X1.astype(np.float64), X2.astype(np.float64))
    return sig2 * np.exp(-r / max(ell, 1e-9))


# ── Matérn-5/2 kernel ────────────────────────────────────────────────────────

def _build_matern52(X1: np.ndarray, X2: np.ndarray, ell: float, sig2: float) -> np.ndarray:
    """k(r) = σ²(1 + √5r/ℓ + 5r²/3ℓ²)exp(−√5r/ℓ); twice mean-square differentiable."""
    r   = _cdist(X1.astype(np.float64), X2.astype(np.float64))
    s5  = math.sqrt(5.0)
    r_l = r / max(ell, 1e-9)
    return sig2 * (1.0 + s5 * r_l + (5.0 / 3.0) * r_l ** 2) * np.exp(-s5 * r_l)


def mle_matern12(slc: np.ndarray, eb_abs: float) -> tuple:
    """MLE for Matérn-1/2 kernel hyperparameters on a 2D slice."""
    H, W   = slc.shape
    flat   = slc.ravel().astype(np.float64)
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    coords = np.column_stack([ys.ravel(), xs.ravel()]).astype(np.float64)
    rng  = np.random.default_rng(42)
    idx  = rng.choice(len(flat), min(MLE_SUBSAMPLE, len(flat)), replace=False)
    pts  = coords[idx]
    vals = flat[idx]
    vals_c = vals - vals.mean()
    sig20  = max(float(np.var(vals_c)), 1e-12)
    noise2 = eb_abs * eb_abs
    r_mat  = _cdist(pts, pts)
    n      = len(pts)
    def nll(log_params):
        ell  = float(np.exp(np.clip(log_params[0], np.log(0.1), np.log(600.0))))
        sig2 = float(np.exp(np.clip(log_params[1], np.log(1e-14), np.log(1e10))))
        K = sig2 * np.exp(-r_mat / ell)
        K[np.diag_indices_from(K)] += noise2 + 1e-8 * sig2
        try:
            c, lower = cho_factor(K, lower=True, check_finite=False)
        except Exception:
            return 1e30
        alpha   = cho_solve((c, lower), vals_c, check_finite=False)
        log_det = 2.0 * np.sum(np.log(np.diag(c)))
        return float(0.5 * (vals_c @ alpha + log_det + n * np.log(2.0 * np.pi)))
    best_val, best_x = None, None
    for ell0 in [1.0, 5.0, 20.0, 100.0]:
        try:
            res = minimize(nll, [np.log(ell0), np.log(sig20)],
                           method='L-BFGS-B', options={'maxiter': 200, 'ftol': 1e-9})
            if best_val is None or res.fun < best_val:
                best_val, best_x = res.fun, res.x
        except Exception:
            pass
    if best_x is None:
        return 5.0, sig20
    ell  = float(np.exp(np.clip(best_x[0], np.log(0.1), np.log(600.0))))
    sig2 = float(np.exp(np.clip(best_x[1], np.log(1e-14), np.log(1e10))))
    return ell, sig2


def mle_matern52(slc: np.ndarray, eb_abs: float) -> tuple:
    """MLE for Matérn-5/2 kernel hyperparameters on a 2D slice."""
    H, W   = slc.shape
    flat   = slc.ravel().astype(np.float64)
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    coords = np.column_stack([ys.ravel(), xs.ravel()]).astype(np.float64)
    rng  = np.random.default_rng(42)
    idx  = rng.choice(len(flat), min(MLE_SUBSAMPLE, len(flat)), replace=False)
    pts  = coords[idx]
    vals = flat[idx]
    vals_c = vals - vals.mean()
    sig20  = max(float(np.var(vals_c)), 1e-12)
    noise2 = eb_abs * eb_abs
    r_mat  = _cdist(pts, pts)
    s5     = math.sqrt(5.0)
    n      = len(pts)
    def nll(log_params):
        ell  = float(np.exp(np.clip(log_params[0], np.log(0.1), np.log(600.0))))
        sig2 = float(np.exp(np.clip(log_params[1], np.log(1e-14), np.log(1e10))))
        r_l  = r_mat / ell
        K    = sig2 * (1.0 + s5 * r_l + (5.0 / 3.0) * r_l ** 2) * np.exp(-s5 * r_l)
        K[np.diag_indices_from(K)] += noise2 + 1e-8 * sig2
        try:
            c, lower = cho_factor(K, lower=True, check_finite=False)
        except Exception:
            return 1e30
        alpha   = cho_solve((c, lower), vals_c, check_finite=False)
        log_det = 2.0 * np.sum(np.log(np.diag(c)))
        return float(0.5 * (vals_c @ alpha + log_det + n * np.log(2.0 * np.pi)))
    best_val, best_x = None, None
    for ell0 in [1.0, 5.0, 20.0, 100.0]:
        try:
            res = minimize(nll, [np.log(ell0), np.log(sig20)],
                           method='L-BFGS-B', options={'maxiter': 200, 'ftol': 1e-9})
            if best_val is None or res.fun < best_val:
                best_val, best_x = res.fun, res.x
        except Exception:
            pass
    if best_x is None:
        return 5.0, sig20
    ell  = float(np.exp(np.clip(best_x[0], np.log(0.1), np.log(600.0))))
    sig2 = float(np.exp(np.clip(best_x[1], np.log(1e-14), np.log(1e10))))
    return ell, sig2


# ── Spatially-varying mean functions (v16) ───────────────────────────────────

def compute_poly_mean(slc: np.ndarray) -> tuple:
    """Fit degree-2 polynomial m(y,x)=a0+a1*(y/H)+a2*(x/W)+a3*(y/H)²+a4*(y/H)(x/W)+a5*(x/W)²."""
    H, W = slc.shape
    flat = slc.ravel().astype(np.float64)
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    y_n = ys.ravel() / H
    x_n = xs.ravel() / W
    A = np.column_stack([np.ones(H * W), y_n, x_n, y_n ** 2, y_n * x_n, x_n ** 2])
    coeffs, _, _, _ = np.linalg.lstsq(A, flat, rcond=None)
    mean_map = (A @ coeffs).reshape(H, W)
    return mean_map, coeffs  # coeffs: 6 float64 = 48 bytes


def compute_block_mean(slc: np.ndarray, block_size: int = 50) -> tuple:
    """Block-averaged mean (block_size×block_size tiles), bilinearly interpolated to full grid."""
    H, W = slc.shape
    n_by = H // block_size
    n_bx = W // block_size
    block_means = np.zeros((n_by, n_bx), dtype=np.float64)
    for by in range(n_by):
        for bx in range(n_bx):
            block_means[by, bx] = slc[by * block_size:(by + 1) * block_size,
                                       bx * block_size:(bx + 1) * block_size].mean()
    yc = np.arange(n_by) * block_size + block_size / 2.0
    xc = np.arange(n_bx) * block_size + block_size / 2.0
    interp = RegularGridInterpolator(
        (yc, xc), block_means,
        method='linear', bounds_error=False, fill_value=None)
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    pts = np.column_stack([ys.ravel().astype(np.float64),
                            xs.ravel().astype(np.float64)])
    mean_map = interp(pts).reshape(H, W)
    return mean_map, block_means.astype(np.float32)  # 100 float32 = 400 bytes


# ── SE kernel MLE (dense fields, unchanged) ──────────────────────────────────

def mle_global_isotropic(slc: np.ndarray, eb_abs: float) -> tuple:
    H, W   = slc.shape
    flat   = slc.ravel().astype(np.float64)
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    coords = np.column_stack([ys.ravel(), xs.ravel()]).astype(np.float64)
    rng  = np.random.default_rng(42)
    idx  = rng.choice(len(flat), min(MLE_SUBSAMPLE, len(flat)), replace=False)
    pts  = coords[idx]
    vals = flat[idx]
    vals_c = vals - vals.mean()
    sig20  = max(float(np.var(vals_c)), 1e-12)
    noise2 = eb_abs * eb_abs
    diff = pts[:, None, :] - pts[None, :, :]
    d2   = (diff ** 2).sum(axis=2)
    n    = len(pts)
    def nll(log_params):
        ell  = float(np.exp(np.clip(log_params[0], np.log(0.3),   np.log(600.0))))
        sig2 = float(np.exp(np.clip(log_params[1], np.log(1e-14), np.log(1e10))))
        K    = sig2 * np.exp(-0.5 * d2 / ell**2)
        K[np.diag_indices_from(K)] += noise2 + 1e-8 * sig2
        try:
            c, lower = cho_factor(K, lower=True, check_finite=False)
        except Exception:
            return 1e30
        alpha   = cho_solve((c, lower), vals_c, check_finite=False)
        log_det = 2.0 * np.sum(np.log(np.diag(c)))
        return float(0.5 * (vals_c @ alpha + log_det + n * np.log(2.0 * np.pi)))
    best_val, best_x = None, None
    for ell0 in [2.0, 5.0, 20.0]:
        try:
            r = minimize(nll, [np.log(ell0), np.log(sig20)],
                         method='L-BFGS-B', options={'maxiter': 150, 'ftol': 1e-9})
            if best_val is None or r.fun < best_val:
                best_val, best_x = r.fun, r.x
        except Exception:
            pass
    if best_x is None:
        return 5.0, sig20
    ell  = float(np.exp(np.clip(best_x[0], np.log(0.3),   np.log(600.0))))
    sig2 = float(np.exp(np.clip(best_x[1], np.log(1e-14), np.log(1e10))))
    return ell, sig2


# ── HP cache ─────────────────────────────────────────────────────────────────

def hp_cache_path(field_name: str, eb: float, kernel: str = 'se') -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f'_{kernel}' if kernel != 'se' else ''
    return CACHE_DIR / f'{field_name}_{eb:.0e}{suffix}_hps.npy'


def load_or_compute_hps(data_in, eb_abs, field_name, eb, kernel='se'):
    cache = hp_cache_path(field_name, eb, kernel)
    if cache.exists():
        hp = np.load(str(cache))
        if hp.shape == (2,):
            ell, sig2 = float(hp[0]), float(hp[1])
            print(f'         [HPs ({kernel}) loaded: {cache.name}  ell={ell:.2f}  sig2={sig2:.3e}]')
            return (ell, sig2), 0.0
    t0 = time.time()
    if kernel == 'm12':
        ell, sig2 = mle_matern12(data_in[SLICE_START], eb_abs)
    elif kernel == 'm52':
        ell, sig2 = mle_matern52(data_in[SLICE_START], eb_abs)
    else:
        ell, sig2 = mle_global_isotropic(data_in[SLICE_START], eb_abs)
    t_mle = time.time() - t0
    np.save(str(cache), np.array([ell, sig2], dtype=np.float32))
    print(f'         [MLE ({kernel}) fitted: ell={ell:.2f}  sig2={sig2:.3e}  t={t_mle:.1f}s]')
    return (ell, sig2), t_mle


# ── QoZ helpers ───────────────────────────────────────────────────────────────

def run_qoz_2d_slice(slc: np.ndarray, eb_abs: float, tmpd: Path, tag: str):
    f_in  = tmpd / f'{tag}_in.f32'
    f_cmp = tmpd / f'{tag}.cmp'
    f_dec = tmpd / f'{tag}_dec.f32'
    slc.astype(np.float32).tofile(f_in)
    res = subprocess.run(
        [QOZ_BIN, '-f', '-i', str(f_in), '-z', str(f_cmp),
         '-M', 'ABS', str(eb_abs), '-q', '4', '-2', '500', '500'],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.decode(errors='replace')[:200])
    cmp_bytes = f_cmp.stat().st_size
    res = subprocess.run(
        [QOZ_BIN, '-f', '-z', str(f_cmp), '-o', str(f_dec), '-2', '500', '500'],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.decode(errors='replace')[:200])
    dec = np.fromfile(f_dec, dtype=np.float32).reshape(500, 500)
    return cmp_bytes, dec


def qoz_encode_resid_2d(resid_field: np.ndarray, eb_abs: float, tmpd: Path, tag: str):
    f_in  = tmpd / f'{tag}_resid_in.f32'
    f_cmp = tmpd / f'{tag}_resid.cmp'
    f_dec = tmpd / f'{tag}_resid_dec.f32'
    resid_field.astype(np.float32).tofile(f_in)
    res = subprocess.run(
        [QOZ_BIN, '-f', '-i', str(f_in), '-z', str(f_cmp),
         '-M', 'ABS', str(eb_abs), '-q', '4', '-2', '500', '500'],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.decode(errors='replace')[:200])
    cmp_bytes = f_cmp.stat().st_size
    res = subprocess.run(
        [QOZ_BIN, '-f', '-z', str(f_cmp), '-o', str(f_dec), '-2', '500', '500'],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.decode(errors='replace')[:200])
    dec = np.fromfile(f_dec, dtype=np.float32).reshape(500, 500)
    return cmp_bytes, dec


# ── PSNR helper ──────────────────────────────────────────────────────────────

def psnr_db(orig: np.ndarray, dec: np.ndarray, dr: float) -> float:
    mse = float(np.mean((orig.astype(np.float64) - dec.astype(np.float64)) ** 2))
    return 20.0 * math.log10(dr / math.sqrt(mse)) if mse > 0 else float('inf')


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print(f'Device: {DEVICE}')
    print(f'QoZ binary: {QOZ_BIN}')
    print(f'HP cache dir: {CACHE_DIR}')
    print(f'v17: SE(all)+predict_gp / const+poly+block mean on ALL fields / QoZ2D(dense)+sz_qe(sparse), slices {SLICE_START}:{SLICE_END}')
    print()

    H, W   = 500, 500
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    zs     = np.zeros(H * W, dtype=np.float64)
    pts_global = np.column_stack([zs,
                                   ys.ravel().astype(np.float64),
                                   xs.ravel().astype(np.float64)])

    with tempfile.TemporaryDirectory() as _tmpd:
        tmpd = Path(_tmpd)

        for field_name, field_type in FIELDS:
            fpath = DATA_DIR / f'{field_name}f48.bin.f32'
            if not fpath.exists():
                print(f'{field_name}: MISSING'); continue

            data_raw = np.fromfile(fpath, dtype=np.float32).reshape(DIMS)
            if field_type == 'sparse':
                data_in = np.log(data_raw.astype(np.float64) + LOG_EPS)
            else:
                data_in = data_raw.astype(np.float64)
            dr       = float(np.ptp(data_in))
            n_slices = SLICE_END - SLICE_START
            N        = n_slices * H * W

            is_sparse = detect_sparse(data_in[SLICE_START])
            flat_ref  = data_in[SLICE_START].ravel()
            frac_near_min = float(np.mean(
                flat_ref < float(flat_ref.min()) + SPARSE_RANGE_PCT * dr))
            kernel_name = 'se'

            print(f'\n{"="*72}')
            print(f'Field: {field_name}  ({field_type})  dr={dr:.4g}'
                  + ('  [log-space]' if field_type == 'sparse' else ''))
            print(f'  sparse_detector: frac_near_min={frac_near_min:.3f}  '
                  f'→ {"SPARSE" if is_sparse else "DENSE"}  '
                  f'→ kernel={kernel_name}')
            print(f'\n  {"EB":>6}  {"method":>18}  {"CR":>8}  {"PSNR(dB)":>9}  '
                  f'{"vs QoZ PSNR":>11}  {"bitrate":>8}  {"time":>6}')
            print(f'  {"-"*6}  {"-"*18}  {"-"*8}  {"-"*9}  {"-"*11}  {"-"*8}  {"-"*6}')

            for eb in EBS:
                eb_abs = eb * dr

                # ── QoZ 2D baseline ──────────────────────────────────────
                t0 = time.time()
                total_q = 0
                dec_q   = np.empty((n_slices, H, W), dtype=np.float64)
                try:
                    for z in range(SLICE_START, SLICE_END):
                        cb, d = run_qoz_2d_slice(
                            data_in[z], eb_abs, tmpd,
                            tag=f'q_{field_name}_{eb:.0e}_z{z:03d}')
                        total_q += cb
                        dec_q[z - SLICE_START] = d
                    t_q  = time.time() - t0
                    cr_q = (N * 4) / total_q
                    br_q = total_q * 8 / N
                    ps_q = psnr_db(data_in[SLICE_START:SLICE_END], dec_q, dr)
                    print(f'  {eb:>6.0e}  {"qoz_2d":>18}  {cr_q:>8.2f}x  '
                          f'{ps_q:>9.2f}  {"(baseline)":>11}  {br_q:>8.4f}  {t_q:>5.1f}s')
                except Exception as e:
                    ps_q = None
                    print(f'  {eb:>6.0e}  {"qoz_2d":>18}  ERROR: {e}')

                # ── global GP v16 ─────────────────────────────────────────
                print(f'         [eb_abs={eb_abs:.4g}]')

                (ell, sig2), t_mle = load_or_compute_hps(
                    data_in, eb_abs, field_name, eb, kernel='se')
                sig_f    = math.sqrt(max(sig2, 0.0))
                sig_n    = max(eb_abs, 1e-14)
                mean_val = float(data_in[SLICE_START].mean())

                k = int(np.clip(np.ceil((500.0 / max(ell, 1.0)) ** 2), K_MIN, K_MAX))
                print(f'         [adaptive k={k}  ell={ell:.2f}  kernel=se]')

                ta = time.time()
                anchor_idx = select_anchors(
                    pts_global, k,
                    ell_z=max(ell, 1.0), ell_xy=max(ell, 1.0),
                    rng=np.random.default_rng(0))
                t_anchor = time.time() - ta

                test_mask = np.ones(H * W, dtype=bool)
                test_mask[anchor_idx] = False
                test_idx  = np.where(test_mask)[0]
                n_test    = len(test_idx)

                mean_methods = ['const', 'poly', 'block']

                for mean_method in mean_methods:
                    t0_gp         = time.time()
                    total_gp      = HP_BYTES
                    total_anc_b   = 0
                    total_resid_b = 0
                    total_mean_b  = 0
                    t_pred        = 0.0
                    t_encode      = 0.0
                    dec_gp        = np.empty((n_slices, H, W), dtype=np.float64)
                    label         = f'gp_v17_{mean_method}'

                    try:
                        for z in range(SLICE_START, SLICE_END):
                            flat     = data_in[z].ravel()
                            anc_vals = flat[anchor_idx]

                            # Compute spatially-varying mean for this slice
                            if mean_method == 'poly':
                                mean_map, params = compute_poly_mean(data_in[z])
                                mean_b_this = len(params) * 8  # 6 float64 = 48 B
                            elif mean_method == 'block':
                                mean_map, block_m = compute_block_mean(data_in[z])
                                mean_b_this = block_m.nbytes  # 100 float32 = 400 B
                            else:
                                mean_map    = None
                                mean_b_this = 0
                            total_mean_b += mean_b_this

                            tp = time.time()
                            all_preds = np.empty(n_test, dtype=np.float64)

                            if mean_map is not None:
                                mean_flat     = mean_map.ravel()
                                m_a           = mean_flat[anchor_idx]
                                m_t           = mean_flat[test_idx]
                                detrended_anc = (anc_vals - m_a).astype(np.float32)
                                for b0 in range(0, n_test, PRED_BATCH):
                                    b1 = min(b0 + PRED_BATCH, n_test)
                                    all_preds[b0:b1] = predict_gp(
                                        pts_global[anchor_idx], detrended_anc,
                                        pts_global[test_idx[b0:b1]],
                                        ell_z=max(ell, 1.0), ell_xy=max(ell, 1.0),
                                        sig_f=sig_f, sig_n=sig_n, mean_val=0.0)
                                all_preds += m_t
                            else:
                                for b0 in range(0, n_test, PRED_BATCH):
                                    b1 = min(b0 + PRED_BATCH, n_test)
                                    all_preds[b0:b1] = predict_gp(
                                        pts_global[anchor_idx], anc_vals,
                                        pts_global[test_idx[b0:b1]],
                                        ell_z=max(ell, 1.0), ell_xy=max(ell, 1.0),
                                        sig_f=sig_f, sig_n=sig_n, mean_val=mean_val)
                            t_pred += time.time() - tp

                            residuals = (flat[test_idx] - all_preds).astype(np.float32)

                            te = time.time()
                            anc_bytes = sz_quantize_encode(anc_vals.astype(np.float32), eb_abs)

                            if is_sparse:
                                resid_bytes_data = sz_quantize_encode(residuals, eb_abs)
                                resid_cmp = len(resid_bytes_data)
                                dec_resid_flat = (
                                    np.round(residuals.astype(np.float64)
                                             / (2.0 * eb_abs)) * 2.0 * eb_abs)
                                rec = np.empty(H * W, dtype=np.float64)
                                rec[anchor_idx] = (
                                    np.round(anc_vals / (2.0 * eb_abs)) * 2.0 * eb_abs)
                                rec[test_idx] = all_preds + dec_resid_flat
                            else:
                                full_resid = np.zeros(H * W, dtype=np.float32)
                                full_resid[test_idx] = residuals
                                resid_cmp, dec_resid_2d = qoz_encode_resid_2d(
                                    full_resid.reshape(H, W), eb_abs, tmpd,
                                    tag=f'gp_{field_name}_{eb:.0e}_z{z:03d}')
                                rec = np.empty(H * W, dtype=np.float64)
                                rec[anchor_idx] = (
                                    np.round(anc_vals / (2.0 * eb_abs)) * 2.0 * eb_abs)
                                rec[test_idx] = (
                                    all_preds
                                    + dec_resid_2d.ravel()[test_idx].astype(np.float64))
                            t_encode += time.time() - te

                            total_anc_b   += len(anc_bytes)
                            total_resid_b += resid_cmp
                            total_gp      += len(anc_bytes) + resid_cmp + mean_b_this
                            dec_gp[z - SLICE_START] = rec.reshape(H, W)

                        t_gp  = time.time() - t0_gp
                        cr_gp = (N * 4) / total_gp
                        br_gp = total_gp * 8 / N
                        ps_gp = psnr_db(data_in[SLICE_START:SLICE_END], dec_gp, dr)
                        delta_psnr = (f'{ps_gp - ps_q:+.2f} dB'
                                      if ps_q is not None else 'N/A')
                        print(f'  {eb:>6.0e}  {label:>18}  {cr_gp:>8.2f}x  '
                              f'{ps_gp:>9.2f}  {delta_psnr:>11}  {br_gp:>8.4f}  {t_gp:>5.1f}s')
                        print(f'         [MLE={t_mle:.1f}s  anchor={t_anchor:.1f}s  '
                              f'pred={t_pred:.1f}s  encode={t_encode:.1f}s]')
                        k_actual  = len(anchor_idx)
                        pct_hp    = 100.0 * HP_BYTES      / total_gp
                        pct_anc   = 100.0 * total_anc_b   / total_gp
                        pct_resid = 100.0 * total_resid_b / total_gp
                        pct_mean  = 100.0 * total_mean_b  / total_gp
                        mean_str  = (f'  mean={total_mean_b}({pct_mean:.1f}%)'
                                     if total_mean_b > 0 else '')
                        print(f'         [bytes: HP={HP_BYTES}({pct_hp:.1f}%)  '
                              f'k={k_actual}  anchors={total_anc_b}({pct_anc:.1f}%)  '
                              f'residuals={total_resid_b}({pct_resid:.1f}%){mean_str}  '
                              f'total={total_gp}  QoZ={total_q}]')
                    except Exception as e:
                        import traceback; traceback.print_exc()
                        print(f'  {eb:>6.0e}  {label:>18}  ERROR: {e}')

    print('\nDone.')


if __name__ == '__main__':
    main()
