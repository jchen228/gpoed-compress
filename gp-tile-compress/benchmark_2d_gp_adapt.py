#!/usr/bin/env python3
"""
benchmark_2d_gp_adapt.py
Tile-based GP prediction per 2D slice vs. QoZ 2D slice-by-slice baseline.

Setup
-----
  500x500 slice → 10x10 = 100 tiles of 50x50 each.
  For each tile: fit isotropic 2D GP kernel (Kronecker MLE, full 2500 points),
  select k=25 anchors via RPCholesky, predict non-anchors, encode residuals.
  Encoding: sz_quantize_encode (QoZ LinearQuantizer + Huffman + zstd) — compiled C++.
  Hyperparameters refit every 10 slices (at z=0,10,20,...,90) per (field,EB).
  HPs cached to disk so subsequent runs skip the MLE step.
  HP storage bytes counted in the compressed total regardless of cache hit.

Baseline
--------
  QoZ binary -q 4 -2 500 500 per slice.  Same eb_abs = eb_rel * dr_full used by
  both methods on every slice (no per-slice renormalization).
"""

import sys, time, tempfile, math, subprocess, json
import numpy as np
from pathlib import Path
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve

sys.path.insert(0, '/Users/jchen228/Desktop/Argonne/batch_gp_pred')
from sz_entropy    import quantize_encode as sz_quantize_encode
from anchor_select import select_anchors
from gp_predict    import predict_gp, DEVICE

QOZ_BIN  = '/Users/jchen228/Desktop/Argonne/QoZ-hybrid/install/bin/qoz'
DATA_DIR = Path('/Users/jchen228/Desktop/Argonne/100x500x500')
CACHE_DIR = Path('/Users/jchen228/Desktop/Argonne/gp_adapt_2d_hps')

DIMS     = (100, 500, 500)
EBS      = [1e-2, 1e-3, 1e-4]
LOG_EPS  = 1e-5

FIELDS = [
    ('U',      'smooth'),
    ('W',      'turbulent'),
    ('QCLOUD', 'sparse'),
]

TILE_SIZE   = 50       # 500 / 50 = 10 tiles per side
N_TILES_1D  = 10       # 10 x 10 = 100 tiles per slice
K_ANCHORS   = 100      # None = adaptive per tile; set to int to override
K_MIN       = 10       # adaptive: minimum anchors per tile
K_MAX       = 500      # adaptive: maximum anchors per tile (20% of 2500)
# Per-EB k override: tighter EBs get more anchors (d_nn needs to drop below ls).
# Keys are the relative EB values in EBS. Missing keys fall back to K_ANCHORS.
K_BY_EB     = {1e-2: 100, 1e-3: 200, 1e-4: 400}
REFIT_EVERY = 10       # refit HPs every this many slices

SLICE_START = 45   # test middle 10 slices for fast iteration
SLICE_END   = 55

HP_BYTES_PER_ENTRY = 12  # (ls_x: float32, ls_y: float32, sig2: float32) = 12 bytes per tile per refit block
ANCHOR_EB_FRAC = 1.0    # anchor storage error = eb_abs * this; 1.0 = same as residuals

# Gibbs (nonstationary) kernel: per-point LS derived from local gradient magnitude.
# GIBBS_SCALE_MIN: LS at high-gradient points = GIBBS_SCALE_MIN * base_ls (floored at 1px).
# GIBBS_GRAD_PCT: gradient percentile used for normalisation (soft saturation).
USE_GIBBS       = False
GIBBS_SCALE_MIN = 0.25
GIBBS_GRAD_PCT  = 85


# ── Gibbs LS field ───────────────────────────────────────────────────────────

def gibbs_ls_field(tile_flat: np.ndarray, tile_size: int,
                   ls_x_base: float, ls_y_base: float) -> tuple:
    """
    Compute per-point Gibbs length scales from local gradient magnitude.

    Smooth regions keep the fitted base LS; high-gradient regions shrink to
    GIBBS_SCALE_MIN * base_ls (floored at 1 pixel).

    Returns (ell_x_arr, ell_y_arr) each of shape (tile_size*tile_size,).
    """
    tile_2d = tile_flat.reshape(tile_size, tile_size)
    gy, gx  = np.gradient(tile_2d)
    dr      = max(tile_2d.max() - tile_2d.min(), 1e-14)
    gmag    = np.sqrt((gy / dr) ** 2 + (gx / dr) ** 2).ravel()
    gmax    = max(float(np.percentile(gmag, GIBBS_GRAD_PCT)), 1e-14)
    g_norm  = np.clip(gmag / gmax, 0.0, 1.0)
    # weight: 1 in smooth regions → GIBBS_SCALE_MIN in sharp regions
    w = GIBBS_SCALE_MIN + (1.0 - GIBBS_SCALE_MIN) * np.exp(-3.0 * g_norm)
    ell_x_arr = np.maximum(ls_x_base * w, 1.0)
    ell_y_arr = np.maximum(ls_y_base * w, 1.0)
    return ell_x_arr, ell_y_arr


# ── QoZ 2D baseline ──────────────────────────────────────────────────────────

def run_qoz_2d_slice(slc: np.ndarray, eb_abs: float, tmpd: Path, tag: str):
    """QoZ -q 4 on a single 500x500 slice. Returns (cmp_bytes, dec_array)."""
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


# ── Kronecker MLE for 2D anisotropic SE kernel ───────────────────────────────

def mle_2d_tile_kronecker(tile_data: np.ndarray, eb_abs: float,
                          ell0_x: float = 20.0, ell0_y: float = 20.0) -> tuple:
    """
    MLE for (ls_x, ls_y, sig2) on a 50x50 tile using the full 2500 points.

    Model: K = sig2 * K_y ⊗ K_x + noise² * I
    where K_x[i,j] = exp(-0.5*(i-j)²/ls_x²)  (along tile columns)
          K_y[i,j] = exp(-0.5*(i-j)²/ls_y²)  (along tile rows)

    Uses Kronecker structure: one 50x50 eigendecomposition per axis per eval,
    then O(n) quadratic form and log-det.

    Returns
    -------
    (ls_x, ls_y, sig2) : fitted hyperparameters
    """
    H, W = tile_data.shape
    vals = tile_data.astype(np.float64).ravel()
    mean_val = float(vals.mean())
    vals_c = vals - mean_val

    sig20 = max(float(np.var(vals_c)), 1e-12)
    noise2 = eb_abs * eb_abs  # R&W §2.2: σ_n² = quantization noise on anchor observations

    idx_y = np.arange(H, dtype=np.float64)  # row indices (y-axis)
    idx_x = np.arange(W, dtype=np.float64)  # col indices (x-axis)

    def neg_log_lik(params):
        ls_x = float(np.exp(np.clip(params[0], -1.0, 6.4)))   # 0.37..600
        ls_y = float(np.exp(np.clip(params[1], -1.0, 6.4)))
        sig2 = float(np.exp(np.clip(params[2], -32.2, 23.0)))  # 1e-14..1e10

        # 1D SE kernels — separate length scales for each axis
        d_x = (idx_x[:, None] - idx_x[None, :]) / ls_x
        K_x = np.exp(-0.5 * d_x * d_x)  # W x W
        d_y = (idx_y[:, None] - idx_y[None, :]) / ls_y
        K_y = np.exp(-0.5 * d_y * d_y)  # H x H

        lam_x, Q_x = np.linalg.eigh(K_x)  # W-eigenvectors
        lam_y, Q_y = np.linalg.eigh(K_y)  # H-eigenvectors

        # Eigenvalues of sig2 * K_y ⊗ K_x + noise² * I
        # outer(lam_y, lam_x)[i,j] = lam_y[i] * lam_x[j]
        eig = sig2 * np.outer(lam_y, lam_x).ravel() + noise2
        eig = np.maximum(eig, 1e-16)

        # Kronecker transform: z_mat = Q_y^T @ Y_mat @ Q_x
        Y_mat = vals_c.reshape(H, W)
        z_mat = Q_y.T @ Y_mat @ Q_x  # H x W
        z     = z_mat.ravel()

        quad    = float(np.sum(z * z / eig))
        log_det = float(np.sum(np.log(eig)))
        return 0.5 * (quad + log_det)

    bounds = [
        (np.log(0.3), np.log(600.0)),   # ls_x
        (np.log(0.3), np.log(600.0)),   # ls_y
        (np.log(1e-14), np.log(1e10)),  # sig2
    ]

    best_nll, best_x = np.inf, None
    # multi-start: isotropic seeds + two anisotropic seeds
    starts = [(2.0, 2.0), (10.0, 10.0), (30.0, 30.0), (2.0, 30.0), (30.0, 2.0)]
    for lsx0, lsy0 in starts:
        try:
            r = minimize(
                neg_log_lik,
                x0=[np.log(lsx0), np.log(lsy0), np.log(sig20)],
                method='L-BFGS-B',
                bounds=bounds,
                options={'maxiter': 200, 'ftol': 1e-9, 'gtol': 1e-6},
            )
            if r.fun < best_nll:
                best_nll, best_x = r.fun, r.x
        except Exception:
            pass

    if best_x is None:
        return float(ell0_x), float(ell0_y), float(sig20)

    ls_x = float(np.exp(np.clip(best_x[0], np.log(0.3), np.log(600.0))))
    ls_y = float(np.exp(np.clip(best_x[1], np.log(0.3), np.log(600.0))))
    sig2 = float(np.exp(np.clip(best_x[2], np.log(1e-14), np.log(1e10))))
    return ls_x, ls_y, sig2


# ── Tile coordinate helpers ───────────────────────────────────────────────────

def tile_grid_points(y0: int, x0: int, H: int, W: int) -> np.ndarray:
    """
    Return (H*W, 3) global [z=0, y, x] integer coords for a tile.
    z-column is 0 so gp_predict/select_anchors work without modification.
    """
    ys, xs = np.meshgrid(np.arange(y0, y0 + H), np.arange(x0, x0 + W),
                         indexing='ij')
    zs = np.zeros(H * W, dtype=np.float64)
    return np.column_stack([zs, ys.ravel().astype(np.float64),
                                xs.ravel().astype(np.float64)])


# ── HP cache ─────────────────────────────────────────────────────────────────

def hp_cache_path(field_name: str, eb: float) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f'{field_name}_{eb:.0e}_hps.npy'


def load_or_compute_hps(data_in: np.ndarray, eb_abs: float,
                        field_name: str, eb: float) -> tuple:
    """
    Returns (hps, t_mle) where hps[0, tile_idx] = (ls_x, ls_y, sig2).
    Single refit at SLICE_START. t_mle is 0 if loaded from cache.
    """
    cache = hp_cache_path(field_name, eb)
    if cache.exists():
        hps = np.load(str(cache))
        n_tiles = N_TILES_1D * N_TILES_1D
        if hps.shape[2] != 3 or hps.shape[0] != 1 or hps.shape[1] != n_tiles:
            print(f'         [HP cache shape mismatch, recomputing]')
            cache.unlink()
        else:
            print(f'         [HPs loaded from cache: {cache.name}]')
            return hps, 0.0

    refit_points = [SLICE_START]
    n_refits = 1
    hps = np.zeros((n_refits, N_TILES_1D * N_TILES_1D, 3), dtype=np.float32)

    t_mle_start = time.time()
    for ri, z in enumerate(refit_points):
        slc = data_in[z]
        for ti, (ty, tx) in enumerate(_tile_iter()):
            tile = slc[ty:ty + TILE_SIZE, tx:tx + TILE_SIZE]
            prev_lsx = float(hps[ri - 1, ti, 0]) if ri > 0 else 20.0
            prev_lsy = float(hps[ri - 1, ti, 1]) if ri > 0 else 20.0
            prev_lsx, prev_lsy = max(prev_lsx, 1.0), max(prev_lsy, 1.0)
            ls_x, ls_y, sig2 = mle_2d_tile_kronecker(
                tile, eb_abs, ell0_x=prev_lsx, ell0_y=prev_lsy)
            hps[ri, ti, 0] = ls_x
            hps[ri, ti, 1] = ls_y
            hps[ri, ti, 2] = sig2
        print(f'         [MLE refit at z={z:3d}: '
              f'ls_x [{hps[ri,:,0].min():.1f},{hps[ri,:,0].max():.1f}] '
              f'ls_y [{hps[ri,:,1].min():.1f},{hps[ri,:,1].max():.1f}] '
              f'sig2 [{hps[ri,:,2].min():.2e},{hps[ri,:,2].max():.2e}]]')

    t_mle = time.time() - t_mle_start
    np.save(str(cache), hps)
    print(f'         [HPs saved to {cache.name}]')
    return hps, t_mle


def _tile_iter():
    """Yield (y0, x0) for each of the 100 50x50 tiles in a 500x500 slice."""
    for ty in range(0, 500, TILE_SIZE):
        for tx in range(0, 500, TILE_SIZE):
            yield ty, tx


# ── PSNR helper ──────────────────────────────────────────────────────────────

def psnr_db(orig: np.ndarray, dec: np.ndarray, dr: float) -> float:
    mse = float(np.mean((orig.astype(np.float64) - dec.astype(np.float64)) ** 2))
    return 20.0 * math.log10(dr / math.sqrt(mse)) if mse > 0 else float('inf')


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print(f'Device: {DEVICE}')
    print(f'QoZ binary: {QOZ_BIN}')
    print(f'HP cache dir: {CACHE_DIR}')
    k_desc = str(K_ANCHORS) if K_ANCHORS is not None else f'adaptive({K_MIN}–{K_MAX})'
    k_eb_desc = ', '.join(f'{e:.0e}→{k}' for e, k in sorted(K_BY_EB.items())) if K_BY_EB else ''
    print(f'Tile: {TILE_SIZE}x{TILE_SIZE}, tiles/slice: '
          f'{N_TILES_1D}x{N_TILES_1D}={N_TILES_1D**2}, '
          f'k={k_desc} anchors/tile ({k_eb_desc}), slices={SLICE_START}:{SLICE_END}, '
          f'1 refit at z={SLICE_START}')
    print()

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
            N        = n_slices * 500 * 500

            print(f'\n{"="*72}')
            print(f'Field: {field_name}  ({field_type})  dr={dr:.4g}'
                  + ('  [log-space]' if field_type == 'sparse' else ''))
            print(f'\n  {"EB":>6}  {"method":>18}  {"CR":>8}  {"PSNR(dB)":>9}  '
                  f'{"bitrate":>8}  {"time":>6}')
            print(f'  {"-"*6}  {"-"*18}  {"-"*8}  {"-"*9}  {"-"*8}  {"-"*6}')

            for eb in EBS:
                eb_abs = eb * dr

                # ── QoZ 2D baseline ──────────────────────────────────────
                t0 = time.time()
                total_q = 0
                dec_q = np.empty((n_slices, 500, 500), dtype=np.float64)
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
                          f'{ps_q:>9.2f}  {br_q:>8.4f}  {t_q:>5.1f}s')
                except Exception as e:
                    print(f'  {eb:>6.0e}  {"qoz_2d":>18}  ERROR: {e}')

                # ── gp_adapt 2D ──────────────────────────────────────────
                print(f'         [eb_abs={eb_abs:.4g}]')

                # Load or compute HPs; always count HP bytes in budget
                hps, t_mle = load_or_compute_hps(data_in, eb_abs, field_name, eb)
                # HP bytes: 1 refit × 100 tiles × 12 bytes
                hp_total_bytes = 1 * N_TILES_1D * N_TILES_1D * HP_BYTES_PER_ENTRY
                # k for this EB: sparse fields use K_ANCHORS (GP finds no structure);
                # structured fields use K_BY_EB to get d_nn below ls at tight EBs
                if K_BY_EB and field_type != 'sparse':
                    k_for_eb = K_BY_EB.get(eb, K_ANCHORS)
                else:
                    k_for_eb = K_ANCHORS

                anc_eb = eb_abs * ANCHOR_EB_FRAC  # anchor quantization bound

                t0 = time.time()
                total_gp      = hp_total_bytes  # count HP storage in budget
                total_anc_b   = 0   # bytes for anchor values
                total_resid_b = 0   # bytes for GP residuals
                k_tiles_seen  = []  # for diagnostics
                dec_gp    = np.empty((n_slices, 500, 500), dtype=np.float64)
                t_anchor  = 0.0   # wall time for RPCholesky anchor selection
                t_pred    = 0.0   # wall time for GP prediction
                t_encode  = 0.0   # wall time for sz_quantize_encode

                try:
                    for z in range(SLICE_START, SLICE_END):
                        slc = data_in[z]
                        refit_idx = 0  # single refit at SLICE_START
                        dec_slc = np.empty((500, 500), dtype=np.float64)

                        for ti, (ty, tx) in enumerate(_tile_iter()):
                            ls_x  = float(hps[refit_idx, ti, 0])
                            ls_y  = float(hps[refit_idx, ti, 1])
                            sig2  = float(hps[refit_idx, ti, 2])
                            sig_f = float(np.sqrt(max(sig2, 1e-14)))
                            # clamp each axis length scale to at least 1 pixel
                            ell_x_tile = max(ls_x, 1.0)
                            ell_y_tile = max(ls_y, 1.0)
                            # geometric mean used only for adaptive-k formula
                            ls_xy = float(np.sqrt(max(ls_x * ls_y, 1e-14)))

                            # adaptive k: enough anchors so d_nn ≈ 25/√k ≤ ls_xy
                            if k_for_eb is not None:
                                k_tile = k_for_eb
                            else:
                                snr = sig2 / max(eb_abs * eb_abs, 1e-30)
                                if snr < 1.0:
                                    k_tile = K_MIN
                                else:
                                    k_tile = int(np.clip(
                                        np.ceil(625.0 / max(ls_xy, 0.1) ** 2),
                                        K_MIN, K_MAX))
                            k_tiles_seen.append(k_tile)

                            tile = slc[ty:ty + TILE_SIZE,
                                       tx:tx + TILE_SIZE]  # (50, 50)
                            tile_flat = tile.ravel()
                            mean_tile = float(tile_flat.mean())
                            n_tile = TILE_SIZE * TILE_SIZE  # 2500

                            pts = tile_grid_points(ty, tx, TILE_SIZE, TILE_SIZE)
                            # (2500, 3): z=0, y_global, x_global

                            # ── Gibbs per-point LS field (optional) ───────
                            if USE_GIBBS:
                                g_lx, g_ly = gibbs_ls_field(
                                    tile_flat, TILE_SIZE,
                                    ell_x_tile, ell_y_tile)
                            else:
                                g_lx = g_ly = None

                            # ── anchor selection ───────────────────────────
                            ta = time.time()
                            anchor_idx = select_anchors(
                                pts, k_tile,
                                ell_z=1.0, ell_xy=1.0,
                                ell_x=ell_x_tile, ell_y=ell_y_tile,
                                ell_x_field=g_lx, ell_y_field=g_ly,
                                rng=np.random.default_rng(0),
                            )
                            t_anchor += time.time() - ta

                            test_mask = np.ones(n_tile, dtype=bool)
                            test_mask[anchor_idx] = False
                            test_idx  = np.where(test_mask)[0]

                            anchor_coords = pts[anchor_idx]      # (k, 3)
                            anchor_vals   = tile_flat[anchor_idx]
                            test_coords   = pts[test_idx]        # (n-k, 3)
                            test_vals     = tile_flat[test_idx]

                            # ── GP prediction ─────────────────────────────
                            tp = time.time()
                            preds = predict_gp(
                                anchor_coords, anchor_vals, test_coords,
                                ell_z=1.0,
                                ell_xy=1.0,
                                ell_x=ell_x_tile, ell_y=ell_y_tile,
                                sig_f=sig_f,
                                sig_n=max(anc_eb, 1e-14),
                                mean_val=mean_tile,
                                ell_x_anc=(g_lx[anchor_idx] if USE_GIBBS else None),
                                ell_y_anc=(g_ly[anchor_idx] if USE_GIBBS else None),
                                ell_x_test=(g_lx[test_idx]  if USE_GIBBS else None),
                                ell_y_test=(g_ly[test_idx]  if USE_GIBBS else None),
                            )
                            t_pred += time.time() - tp

                            residuals = (test_vals - preds).astype(np.float32)

                            # ── encode (compiled QoZ pipeline) ────────────
                            te = time.time()
                            anc_bytes  = sz_quantize_encode(
                                anchor_vals.astype(np.float32), anc_eb)
                            resid_bytes = sz_quantize_encode(residuals, eb_abs)
                            t_encode += time.time() - te

                            total_anc_b   += len(anc_bytes)
                            total_resid_b += len(resid_bytes)
                            total_gp += len(anc_bytes) + len(resid_bytes)

                            # reconstruct for PSNR: simulate actual decompression
                            # anchors: quantized → nearest bin centre (error ≤ eb_abs)
                            # non-anchors: GP prediction + decoded residuals
                            rec_tile = np.empty(n_tile, dtype=np.float64)
                            rec_tile[anchor_idx] = (
                                np.round(anchor_vals / (2.0 * anc_eb)) * 2.0 * anc_eb)
                            decoded_resid = (
                                np.round(residuals.astype(np.float64) / (2.0 * eb_abs))
                                * 2.0 * eb_abs)
                            rec_tile[test_idx] = preds + decoded_resid
                            dec_slc[ty:ty + TILE_SIZE,
                                    tx:tx + TILE_SIZE] = rec_tile.reshape(TILE_SIZE, TILE_SIZE)

                        dec_gp[z - SLICE_START] = dec_slc

                    t_gp  = time.time() - t0
                    cr_gp = (N * 4) / total_gp
                    br_gp = total_gp * 8 / N
                    ps_gp = psnr_db(data_in[SLICE_START:SLICE_END], dec_gp, dr)
                    print(f'  {eb:>6.0e}  {"gp_adapt_2d":>18}  {cr_gp:>8.2f}x  '
                          f'{ps_gp:>9.2f}  {br_gp:>8.4f}  {t_gp:>5.1f}s')
                    print(f'         [MLE={t_mle:.1f}s  anchor={t_anchor:.1f}s  '
                          f'pred={t_pred:.1f}s  encode={t_encode:.1f}s]')
                    pct_hp    = 100.0 * hp_total_bytes / total_gp
                    pct_anc   = 100.0 * total_anc_b   / total_gp
                    pct_resid = 100.0 * total_resid_b / total_gp
                    k_arr = np.array(k_tiles_seen)
                    print(f'         [bytes: HP={hp_total_bytes}({pct_hp:.1f}%)  '
                          f'anchors={total_anc_b}({pct_anc:.1f}%)  '
                          f'residuals={total_resid_b}({pct_resid:.1f}%)  '
                          f'total={total_gp}  QoZ={total_q}]')
                    if K_ANCHORS is None:
                        print(f'         [k per tile: min={k_arr.min()}  '
                              f'median={int(np.median(k_arr))}  '
                              f'max={k_arr.max()}  mean={k_arr.mean():.0f}]')

                except Exception as e:
                    import traceback; traceback.print_exc()
                    print(f'  {eb:>6.0e}  {"gp_adapt_2d":>18}  EXCEPTION: {e}')
                print()

    print('\nDone.')


if __name__ == '__main__':
    main()
