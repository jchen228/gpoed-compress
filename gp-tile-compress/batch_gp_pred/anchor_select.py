"""
anchor_select.py -- Select k anchor points from a tile via CholeskyGKS.

CholeskyGKS runs on a random subsample of candidate points (N_CAND),
not on all n_tile points.  This keeps cost O(N_CAND * r) instead of
O(n_tile * r).

The fast path (_rpcholesky_se3d) inlines the 3D anisotropic SE kernel
directly into the RPCholesky loop, eliminating per-iteration Python
callable overhead and array allocation.  This is ~10× faster than
routing through the pivoted_cholesky / make_kernel callable interface.
"""

import numpy as np
from rpgks import rpgks

N_CAND_DEFAULT = 500    # max candidate points fed to CholeskyGKS
# Bottleneck: GKS does SVD(F) where F is (n_cand, r) — cost is O(n_cand * r^2).
# With n_cand=5000, r=128: ~82M ops per tile * 1024 tiles = ~90s just for SVD.
# n_cand=500 gives 10x speedup with minimal quality loss on 25x32x32 tiles.


def _rpcholesky_gibbs_2d(pts: np.ndarray,
                          ell_x_arr: np.ndarray, ell_y_arr: np.ndarray,
                          r: int, sig_f: float = 1.0,
                          rng=None) -> np.ndarray:
    """
    Randomly-pivoted Cholesky for a 2D Gibbs (nonstationary SE) kernel.

    ell_x_arr, ell_y_arr : (n,) per-point length scales (positive).
    Returns F of shape (n, r_actual).
    """
    if rng is None:
        rng = np.random.default_rng(0)

    pts = np.asarray(pts, dtype=np.float64)
    n   = pts.shape[0]
    r   = min(r, n)

    px  = pts[:, 2]
    py  = pts[:, 1]
    s2  = sig_f ** 2

    diag = np.full(n, s2)
    F    = np.zeros((n, r))
    actual = 0

    for i in range(r):
        total = diag.sum()
        if total <= 0:
            break
        si = int(rng.choice(n, p=diag / total))

        lxi = ell_x_arr[si]
        lyi = ell_y_arr[si]
        lx_sum2 = ell_x_arr ** 2 + lxi ** 2   # (n,)
        ly_sum2 = ell_y_arr ** 2 + lyi ** 2
        fac_x   = np.sqrt(2.0 * ell_x_arr * lxi / lx_sum2)
        fac_y   = np.sqrt(2.0 * ell_y_arr * lyi / ly_sum2)
        d_x     = (px - px[si]) ** 2 / lx_sum2
        d_y     = (py - py[si]) ** 2 / ly_sum2
        g       = s2 * fac_x * fac_y * np.exp(-d_x - d_y)

        if i > 0:
            g -= F[:, :i] @ F[si, :i]

        g_si = g[si]
        if g_si <= 0:
            break
        F[:, i] = g / np.sqrt(g_si)
        diag   -= F[:, i] ** 2
        np.maximum(diag, 0, out=diag)
        actual  = i + 1

    return F[:, :actual]


def _rpcholesky_se3d(pts: np.ndarray, r: int,
                     ell_z: float, ell_xy: float,
                     sig_f: float = 1.0,
                     ell_x: float = None, ell_y: float = None,
                     rng=None) -> np.ndarray:
    """
    Randomly-pivoted Cholesky for the 3D anisotropic SE kernel, vectorized.

    If ell_x and ell_y are provided they override ell_xy for the x and y axes
    separately, enabling a fully anisotropic 2D kernel.

    Returns F of shape (n, r_actual) where r_actual <= r.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    pts = np.asarray(pts, dtype=np.float64)
    n   = pts.shape[0]
    r   = min(r, n)

    pz  = pts[:, 0]
    py  = pts[:, 1]
    px  = pts[:, 2]
    iz  = 1.0 / ell_z
    iy  = 1.0 / (ell_y if ell_y is not None else ell_xy)
    ix  = 1.0 / (ell_x if ell_x is not None else ell_xy)
    s2  = sig_f ** 2

    diag = np.full(n, s2)
    F    = np.zeros((n, r))

    actual = 0
    for i in range(r):
        total = diag.sum()
        if total <= 0:
            break
        si = int(rng.choice(n, p=diag / total))

        # K[:, si] for the SE kernel — fully vectorized, no callable
        dz = (pz - pz[si]) * iz
        dy = (py - py[si]) * iy
        dx = (px - px[si]) * ix
        g  = s2 * np.exp(-0.5 * (dz*dz + dy*dy + dx*dx))

        if i > 0:
            g -= F[:, :i] @ F[si, :i]

        g_si = g[si]
        if g_si <= 0:
            break
        F[:, i] = g / np.sqrt(g_si)
        diag   -= F[:, i] ** 2
        np.maximum(diag, 0, out=diag)
        actual  = i + 1

    return F[:, :actual]


def select_anchors(pts: np.ndarray, k: int,
                   ell_z: float, ell_xy: float,
                   sig_f: float = 1.0,
                   rp_rank_multiplier: int = 2,
                   n_cand: int = N_CAND_DEFAULT,
                   ell_x: float = None, ell_y: float = None,
                   ell_x_field: np.ndarray = None,
                   ell_y_field: np.ndarray = None,
                   rng=None) -> np.ndarray:
    """
    Select k anchor indices from candidate points via CholeskyGKS.

    Parameters
    ----------
    pts    : (n, 3) array of [z, y, x] coordinates (full tile grid)
    k      : number of anchors to select
    ell_z, ell_xy : kernel length scales (fitted before calling this)
    sig_f  : kernel amplitude
    ell_x, ell_y  : optional per-axis overrides for ell_xy (anisotropic kernel)
    rp_rank_multiplier : rank of RPCholesky factor = k * multiplier
    n_cand : size of random subsample; if n <= n_cand all points are used
    rng    : np.random.Generator for reproducibility

    Returns
    -------
    anchor_idx : (k,) int array of 0-based indices into pts
    """
    if rng is None:
        rng = np.random.default_rng(0)

    n = pts.shape[0]

    if n <= n_cand:
        sub_pts     = pts
        sub_to_full = np.arange(n)
    else:
        sub_idx     = rng.choice(n, n_cand, replace=False)
        sub_pts     = pts[sub_idx]
        sub_to_full = sub_idx

    r = min(k * rp_rank_multiplier, len(sub_pts))

    if ell_x_field is not None and ell_y_field is not None:
        # Gibbs (nonstationary) path: per-point LS arrays
        sub_lx = ell_x_field[sub_to_full] if n > n_cand else ell_x_field
        sub_ly = ell_y_field[sub_to_full] if n > n_cand else ell_y_field
        F = _rpcholesky_gibbs_2d(sub_pts, sub_lx, sub_ly, r, sig_f, rng=rng)
    else:
        F = _rpcholesky_se3d(sub_pts, r, ell_z, ell_xy, sig_f,
                             ell_x=ell_x, ell_y=ell_y, rng=rng)

    k_actual       = min(k, F.shape[1])
    sub_anchor_idx = rpgks(F, k_actual)
    anchor_idx     = sub_to_full[sub_anchor_idx]
    return anchor_idx
