"""
gp_predict.py -- GP posterior mean via KRR with GPU-accelerated kernel evaluation.

alpha  = (K_aa + sig_n^2 * I)^{-1} * y_anchors     [CPU Cholesky, small k x k]
pred_i = K(test_i, anchors) @ alpha                  [GPU if available, else CPU]

GPU path  : uses torch.exp + torch.mm on CUDA.
            CHUNK_GPU is set large (2M) to fully utilize A100-class cards.
CPU path  : chunked numpy, used automatically when no GPU is available.
"""

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve

CHUNK_GPU = 2_000_000   # test points per GPU kernel launch (tuned for A100 80GB)
CHUNK_CPU = 100_000     # test points per CPU numpy chunk


def _best_device() -> str:
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


DEVICE = _best_device()


# ── CPU numpy kernel (used for K_aa and CPU fallback) ────────────────────────

def _kernel_np(A: np.ndarray, B: np.ndarray,
               ell_z: float, ell_xy: float, sig_f: float) -> np.ndarray:
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    dz = (A[:, 0:1] - B[:, 0].reshape(1, -1)) / ell_z
    dy = (A[:, 1:2] - B[:, 1].reshape(1, -1)) / ell_xy
    dx = (A[:, 2:3] - B[:, 2].reshape(1, -1)) / ell_xy
    return sig_f**2 * np.exp(-0.5 * (dz*dz + dy*dy + dx*dx))


# ── GPU torch kernel (chunked to avoid OOM) ──────────────────────────────────

def _predict_torch(test_coords: np.ndarray,
                   anchor_coords: np.ndarray,
                   alpha: np.ndarray,
                   ell_z: float, ell_xy: float,
                   sig_f: float, mean_val: float,
                   device: str) -> np.ndarray:
    """K(test, anchors) @ alpha on GPU, returned as float64 numpy."""
    dev  = torch.device(device)
    iz   = float(1.0 / ell_z)
    ixy  = float(1.0 / ell_xy)
    s2   = float(sig_f ** 2)

    # anchor tensors live on GPU for the whole call
    ac = torch.tensor(anchor_coords, dtype=torch.float32, device=dev)  # (k, 3)
    al = torch.tensor(alpha,         dtype=torch.float32, device=dev)  # (k,)

    n     = len(test_coords)
    preds = np.empty(n, dtype=np.float64)

    for start in range(0, n, CHUNK_GPU):
        end = min(start + CHUNK_GPU, n)
        tc  = torch.tensor(test_coords[start:end],
                           dtype=torch.float32, device=dev)   # (chunk, 3)
        # (chunk, k) kernel matrix
        dz = (tc[:, 0:1] - ac[:, 0].unsqueeze(0)) * iz
        dy = (tc[:, 1:2] - ac[:, 1].unsqueeze(0)) * ixy
        dx = (tc[:, 2:3] - ac[:, 2].unsqueeze(0)) * ixy
        K_chunk = s2 * torch.exp(-0.5 * (dz*dz + dy*dy + dx*dx))
        preds[start:end] = (K_chunk @ al + mean_val).cpu().numpy()

    return preds


def _predict_cpu(test_coords: np.ndarray,
                 anchor_coords: np.ndarray,
                 alpha: np.ndarray,
                 ell_z: float, ell_xy: float,
                 sig_f: float, mean_val: float) -> np.ndarray:
    preds = np.empty(len(test_coords), dtype=np.float64)
    for start in range(0, len(test_coords), CHUNK_CPU):
        end     = min(start + CHUNK_CPU, len(test_coords))
        K_ta    = _kernel_np(test_coords[start:end], anchor_coords,
                             ell_z, ell_xy, sig_f)
        preds[start:end] = K_ta @ alpha + mean_val
    return preds


# ── Public API ────────────────────────────────────────────────────────────────

def predict_gp(anchor_coords: np.ndarray,
               anchor_vals:   np.ndarray,
               test_coords:   np.ndarray,
               ell_z: float,  ell_xy: float,
               sig_f:  float = 1.0,
               sig_n:  float = 1e-3,
               mean_val: float = 0.0,
               device: str = DEVICE) -> np.ndarray:
    """
    GP posterior mean at test_coords conditioned on lossless anchors.

    K_aa Cholesky solve runs on CPU (small k x k, stays float64).
    K_ta kernel + matmul runs on GPU (CUDA preferred) when available,
    falling back to chunked numpy on CPU.

    Parameters
    ----------
    anchor_coords : (k, 3) [z, y, x] integer grid coordinates
    anchor_vals   : (k,)   field values at anchors
    test_coords   : (m, 3) coordinates of non-anchor points
    ell_z, ell_xy : length scales (from per-tile ACF estimator)
    sig_f, sig_n  : kernel amplitude and noise std (regularisation)
    mean_val      : GP prior mean (subtracted before solve, added back)
    device        : 'cuda', 'mps', or 'cpu' (auto-detected by default)

    Returns
    -------
    pred : (m,) float64 GP posterior mean
    """
    anchor_coords = np.asarray(anchor_coords, dtype=np.float64)
    anchor_vals   = np.asarray(anchor_vals,   dtype=np.float64)
    k             = len(anchor_coords)

    # ── alpha on CPU (float64 Cholesky, k x k matrix) ───────────────────────
    K_aa   = _kernel_np(anchor_coords, anchor_coords, ell_z, ell_xy, sig_f)
    K_aa  += sig_n**2 * np.eye(k)
    c, low = cho_factor(K_aa, lower=True)
    alpha  = cho_solve((c, low), anchor_vals - mean_val)   # (k,)

    # ── prediction (GPU if available, else CPU) ───────────────────────────────
    if device in ('cuda', 'mps'):
        try:
            return _predict_torch(test_coords, anchor_coords, alpha,
                                  ell_z, ell_xy, sig_f, mean_val, device)
        except Exception:
            pass   # fall through to CPU on any GPU error

    return _predict_cpu(test_coords, anchor_coords, alpha,
                        ell_z, ell_xy, sig_f, mean_val)
