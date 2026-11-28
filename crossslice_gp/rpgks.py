"""
rpgks.py  --  Python equivalent of rpgks.m

Given a low-rank factor F (from pivoted Cholesky), selects k sensor
indices via column subset selection on the left singular vectors of F.

This is the "GKS step" applied to the RP Cholesky factor.
"""

import numpy as np
from scipy.linalg import qr


def rpgks(F, k):
    """
    Column subset selection on the SVD of F.

    Parameters
    ----------
    F : (n, r) array  -- low-rank factor (e.g. from pivoted_cholesky)
    k : int           -- number of sensors to select

    Returns
    -------
    pk_rp : (k,) int array  -- selected sensor indices (0-based)

    MATLAB-vs-Python flags
    ----------------------
    * MATLAB: [u,~,~] = svd(F, 0)  -- 'economy' SVD
      NumPy:  u, _, _ = np.linalg.svd(F, full_matrices=False)
      Both give U of shape (n, min(n,r)).

    * MATLAB: [~,~,p] = qr(u_k', 'vector')  -- column-pivoted QR,
      returns permutation as a vector p.
      SciPy:  _, _, p = scipy.linalg.qr(u_k.T, pivoting=True)
      Same result; p is the 0-based permutation vector.

    * MATLAB's p(1:k) gives the first k pivot indices (1-based).
      Python's p[:k] gives the first k pivot indices (0-based). No +1/-1
      adjustment needed as long as pk_rp is used consistently as 0-based.
    """

    # Economy SVD of F: U is (n, r), only left singular vectors needed
    U, _, _ = np.linalg.svd(F, full_matrices=False)

    # Take first k left singular vectors
    u_k = U[:, :k]                          # (n, k)

    # Column-pivoted QR of u_k^T:
    # scipy qr with pivoting=True returns (Q, R, P) where
    # u_k.T[:, P] = Q @ R  -- P is the column permutation (0-based)
    _, _, p = qr(u_k.T, pivoting=True)

    pk_rp = p[:k]                           # first k pivot indices (0-based)
    return pk_rp
