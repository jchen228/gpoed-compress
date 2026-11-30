"""
pivoted_cholesky.py  --  Python equivalent of pivotedcholesky.m

Builds a low-rank Cholesky factor F (n x k) using either:
  - 'greedy'     : deterministic pivoted Cholesky (picks largest diagonal)
  - 'rpcholesky' : randomly pivoted Cholesky (samples proportional to diagonal)

MATLAB note:
    MATLAB's randsample(n, 1, true, weights) draws one weighted sample.
    NumPy equivalent: np.random.choice(n, p=weights/weights.sum()).
"""

import numpy as np


def pivoted_cholesky(kernel, pts, k, method='rpcholesky', rng=None):
    """
    Low-rank pivoted Cholesky factorisation.

    Parameters
    ----------
    kernel : callable  -- kernel(A, B) returns (len(A) x len(B)) matrix
    pts    : (n, D) array  -- candidate sensor locations
    k      : int           -- target rank
    method : str           -- 'greedy' or 'rpcholesky'
    rng    : np.random.Generator or None  -- for reproducibility

    Returns
    -------
    F : (n, k) array  -- low-rank Cholesky factor; approx K ≈ F @ F.T
    S : (k,) int array -- pivot indices selected (0-based)
    i : int            -- number of columns computed (may be < k if terminated early)

    MATLAB-vs-Python flags
    ----------------------
    * MATLAB indices are 1-based; S here is 0-based.
    * np.random.choice(n, p=w) replaces MATLAB's randsample(n,1,true,w).
    * Python's range(k) is equivalent to MATLAB's 1:k (but 0-based).
    * diags.*(diags>=0) in MATLAB clips negatives to 0;
      np.maximum(diags, 0) does the same in NumPy.
    """

    if rng is None:
        rng = np.random.default_rng()   # reproducible default generator

    n = pts.shape[0]

    # Diagonal of the kernel matrix (all entries equal for SE kernel at r=0)
    # kernel(pts[0], pts[0]) gives the self-covariance (scalar)
    diags = kernel(pts[[0], :], pts[[0], :]).item() * np.ones(n)

    F = np.zeros((n, k))
    S = np.zeros(k, dtype=int)

    i = 0
    for i in range(k):

        # --- pivot selection ---
        if method == 'greedy':
            si = int(np.argmax(diags))      # index of largest diagonal entry

        elif method == 'rpcholesky':
            total = diags.sum()
            if total <= 0 or not np.any(diags / total > 0):
                print(f'sensor selection terminated early at k={i}')
                break
            weights = diags / total
            # np.random.choice samples one index with given probability weights
            si = int(rng.choice(n, p=weights))

        else:
            raise ValueError(f"Method '{method}' not implemented. Use 'greedy' or 'rpcholesky'.")

        S[i] = si

        # --- update step ---
        # g = K(:, si) - F[:,0:i] @ F[si, 0:i].T
        g = kernel(pts, pts[[si], :]).ravel()       # (n,)  K(all pts, pivot pt)
        if i > 0:
            g = g - F[:, :i] @ F[si, :i]            # subtract accumulated rank

        # normalise so that the column norm of R = 1
        g_si = g[si]
        if g_si <= 0:
            print(f'Non-positive pivot at i={i}, stopping early.')
            break
        F[:, i] = g / np.sqrt(g_si)

        # --- update residual diagonal, clip negatives to zero ---
        diags = diags - F[:, i]**2
        diags = np.maximum(diags, 0)                # equivalent to MATLAB diags.*(diags>=0)

    return F, S, i
