"""
gp_predict.py -- GP posterior mean via KRR with GPU-accelerated kernel evaluation.

alpha  = (K_aa + sig_n^2 * I)^{-1} * y_anchors     [CPU Cholesky, small k×k]
pred_i = K(test_i, anchors) @ alpha                  [GPU if available, else CPU]

GPU path  : uses torch.exp + torch.mm on MPS (Apple Silicon) or CUDA (HPC).
            On Apple Silicon, MPS uses unified memory so there is no host↔device
            copy cost.  On CUDA clusters, the large K_ta matmul dominates and
            GPU throughput easily offsets the small transfer.
CPU path  : chunked numpy, used automatically when no GPU is available.
"""

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve

CHUNK_GPU = 500_000   # test points per GPU kernel launch
CHUNK_CPU = 100_000   # test points per CPU numpy chunk


def _best_device() -> str:
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


DEVICE = _best_device()


# ── CPU numpy kernel (used for K_aa and CPU fallback) ────────────────────────

def _kernel_gibbs_np(A: np.ndarray, B: np.ndarray,
                     ell_z: float, sig_f: float,
                     ell_x_A: np.ndarray, ell_y_A: np.ndarray,
                     ell_x_B: np.ndarray, ell_y_B: np.ndarray) -> np.ndarray:
    """Gibbs nonstationary SE kernel with per-point x/y length scales."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    lxa = ell_x_A[:, None];  lxb = ell_x_B[None, :]   # broadcast (nA,nB)
    lya = ell_y_A[:, None];  lyb = ell_y_B[None, :]
    lx_sum2 = lxa ** 2 + lxb ** 2
    ly_sum2 = lya ** 2 + lyb ** 2
    fac_x   = np.sqrt(2.0 * lxa * lxb / lx_sum2)
    fac_y   = np.sqrt(2.0 * lya * lyb / ly_sum2)
    dz = (A[:, 0:1] - B[:, 0].reshape(1, -1)) / ell_z
    dy = (A[:, 1:2] - B[:, 1].reshape(1, -1)) ** 2 / ly_sum2
    dx = (A[:, 2:3] - B[:, 2].reshape(1, -1)) ** 2 / lx_sum2
    return sig_f ** 2 * fac_x * fac_y * np.exp(-0.5 * dz * dz - dy - dx)


def _kernel_np(A: np.ndarray, B: np.ndarray,
               ell_z: float, ell_xy: float, sig_f: float,
               ell_x: float = None, ell_y: float = None) -> np.ndarray:
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    _ex = ell_x if ell_x is not None else ell_xy
    _ey = ell_y if ell_y is not None else ell_xy
    dz = (A[:, 0:1] - B[:, 0].reshape(1, -1)) / ell_z
    dy = (A[:, 1:2] - B[:, 1].reshape(1, -1)) / _ey
    dx = (A[:, 2:3] - B[:, 2].reshape(1, -1)) / _ex
    return sig_f**2 * np.exp(-0.5 * (dz*dz + dy*dy + dx*dx))


# ── GPU torch kernel (chunked to avoid OOM) ──────────────────────────────────

def _predict_torch(test_coords: np.ndarray,
                   anchor_coords: np.ndarray,
                   alpha: np.ndarray,
                   ell_z: float, ell_xy: float,
                   sig_f: float, mean_val: float,
                   device: str,
                   ell_x: float = None, ell_y: float = None) -> np.ndarray:
    """K(test, anchors) @ alpha on GPU, returned as float64 numpy."""
    dev  = torch.device(device)
    iz   = float(1.0 / ell_z)
    _ex  = ell_x if ell_x is not None else ell_xy
    _ey  = ell_y if ell_y is not None else ell_xy
    ix   = float(1.0 / _ex)
    iy   = float(1.0 / _ey)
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
        dy = (tc[:, 1:2] - ac[:, 1].unsqueeze(0)) * iy
        dx = (tc[:, 2:3] - ac[:, 2].unsqueeze(0)) * ix
        K_chunk = s2 * torch.exp(-0.5 * (dz*dz + dy*dy + dx*dx))
        preds[start:end] = (K_chunk @ al + mean_val).cpu().numpy()

    return preds


def _predict_torch_gibbs(test_coords: np.ndarray,
                          anchor_coords: np.ndarray,
                          alpha: np.ndarray,
                          ell_z: float, sig_f: float, mean_val: float,
                          ell_x_test: np.ndarray, ell_y_test: np.ndarray,
                          ell_x_anc: np.ndarray,  ell_y_anc: np.ndarray,
                          device: str) -> np.ndarray:
    """Gibbs kernel K(test, anchors) @ alpha on GPU."""
    dev = torch.device(device)
    s2  = float(sig_f ** 2)
    iz  = float(1.0 / ell_z)

    ac   = torch.tensor(anchor_coords, dtype=torch.float32, device=dev)
    al   = torch.tensor(alpha,         dtype=torch.float32, device=dev)
    lxa  = torch.tensor(ell_x_anc,     dtype=torch.float32, device=dev)
    lya  = torch.tensor(ell_y_anc,     dtype=torch.float32, device=dev)

    n     = len(test_coords)
    preds = np.empty(n, dtype=np.float64)

    for start in range(0, n, CHUNK_GPU):
        end  = min(start + CHUNK_GPU, n)
        tc   = torch.tensor(test_coords[start:end], dtype=torch.float32, device=dev)
        lxt  = torch.tensor(ell_x_test[start:end],  dtype=torch.float32, device=dev)
        lyt  = torch.tensor(ell_y_test[start:end],  dtype=torch.float32, device=dev)

        # (chunk, k) broadcast
        lxa_ = lxa.unsqueeze(0);  lxt_ = lxt.unsqueeze(1)
        lya_ = lya.unsqueeze(0);  lyt_ = lyt.unsqueeze(1)
        lx_sum2 = lxt_ ** 2 + lxa_ ** 2
        ly_sum2 = lyt_ ** 2 + lya_ ** 2
        fac_x   = torch.sqrt(2.0 * lxt_ * lxa_ / lx_sum2)
        fac_y   = torch.sqrt(2.0 * lyt_ * lya_ / ly_sum2)
        dz = (tc[:, 0:1] - ac[:, 0].unsqueeze(0)) * iz
        dy = (tc[:, 1:2] - ac[:, 1].unsqueeze(0)) ** 2 / ly_sum2
        dx = (tc[:, 2:3] - ac[:, 2].unsqueeze(0)) ** 2 / lx_sum2
        K_chunk = s2 * fac_x * fac_y * torch.exp(-0.5 * dz * dz - dy - dx)
        preds[start:end] = (K_chunk @ al + mean_val).cpu().numpy()

    return preds


def _predict_cpu_gibbs(test_coords: np.ndarray,
                        anchor_coords: np.ndarray,
                        alpha: np.ndarray,
                        ell_z: float, sig_f: float, mean_val: float,
                        ell_x_test: np.ndarray, ell_y_test: np.ndarray,
                        ell_x_anc: np.ndarray,  ell_y_anc: np.ndarray) -> np.ndarray:
    preds = np.empty(len(test_coords), dtype=np.float64)
    for start in range(0, len(test_coords), CHUNK_CPU):
        end  = min(start + CHUNK_CPU, len(test_coords))
        K_ta = _kernel_gibbs_np(test_coords[start:end], anchor_coords,
                                ell_z, sig_f,
                                ell_x_test[start:end], ell_y_test[start:end],
                                ell_x_anc, ell_y_anc)
        preds[start:end] = K_ta @ alpha + mean_val
    return preds


def _predict_cpu(test_coords: np.ndarray,
                 anchor_coords: np.ndarray,
                 alpha: np.ndarray,
                 ell_z: float, ell_xy: float,
                 sig_f: float, mean_val: float,
                 ell_x: float = None, ell_y: float = None) -> np.ndarray:
    preds = np.empty(len(test_coords), dtype=np.float64)
    for start in range(0, len(test_coords), CHUNK_CPU):
        end     = min(start + CHUNK_CPU, len(test_coords))
        K_ta    = _kernel_np(test_coords[start:end], anchor_coords,
                             ell_z, ell_xy, sig_f, ell_x=ell_x, ell_y=ell_y)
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
               device: str = DEVICE,
               ell_x: float = None, ell_y: float = None,
               ell_x_anc: np.ndarray = None, ell_y_anc: np.ndarray = None,
               ell_x_test: np.ndarray = None, ell_y_test: np.ndarray = None) -> np.ndarray:
    """
    GP posterior mean at test_coords conditioned on lossless anchors.

    K_aa Cholesky solve runs on CPU (small k×k, stays float64).
    K_ta kernel + matmul runs on GPU (MPS or CUDA) when available,
    falling back to chunked numpy on CPU.

    Parameters
    ----------
    anchor_coords : (k, 3) [z, y, x] integer grid coordinates
    anchor_vals   : (k,)   field values at anchors
    test_coords   : (m, 3) coordinates of non-anchor points
    ell_z, ell_xy : length scales (from per-tile ACF estimator)
    ell_x, ell_y  : optional per-axis overrides for ell_xy (anisotropic kernel)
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

    gibbs = (ell_x_anc is not None and ell_y_anc is not None
             and ell_x_test is not None and ell_y_test is not None)

    # ── alpha on CPU (float64 Cholesky, k×k matrix) ──────────────────────────
    if gibbs:
        K_aa = _kernel_gibbs_np(anchor_coords, anchor_coords, ell_z, sig_f,
                                ell_x_anc, ell_y_anc, ell_x_anc, ell_y_anc)
    else:
        K_aa = _kernel_np(anchor_coords, anchor_coords, ell_z, ell_xy, sig_f,
                          ell_x=ell_x, ell_y=ell_y)
    K_aa  += sig_n**2 * np.eye(k)
    c, low = cho_factor(K_aa, lower=True)
    alpha  = cho_solve((c, low), anchor_vals - mean_val)   # (k,)

    # ── prediction (GPU if available, else CPU) ───────────────────────────────
    if gibbs:
        if device in ('cuda', 'mps'):
            try:
                return _predict_torch_gibbs(test_coords, anchor_coords, alpha,
                                            ell_z, sig_f, mean_val,
                                            ell_x_test, ell_y_test,
                                            ell_x_anc, ell_y_anc, device)
            except Exception:
                pass
        return _predict_cpu_gibbs(test_coords, anchor_coords, alpha,
                                  ell_z, sig_f, mean_val,
                                  ell_x_test, ell_y_test,
                                  ell_x_anc, ell_y_anc)

    if device in ('cuda', 'mps'):
        try:
            return _predict_torch(test_coords, anchor_coords, alpha,
                                  ell_z, ell_xy, sig_f, mean_val, device,
                                  ell_x=ell_x, ell_y=ell_y)
        except Exception:
            pass   # fall through to CPU on any GPU error

    return _predict_cpu(test_coords, anchor_coords, alpha,
                        ell_z, ell_xy, sig_f, mean_val,
                        ell_x=ell_x, ell_y=ell_y)
