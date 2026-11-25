#!/usr/bin/env python3
"""
Regression tests for rp_cholesky_select (RPCholesky anchor selection).

The defect these pin down: `residual` IS the Schur-complement diagonal, so
`residual[idx] - dot(gp, gp)` subtracts dot(gp,gp) twice. Once the accumulated
dot(gp,gp) exceeds sig2/2 the pivot scale goes negative, is clamped to 1e-15,
and dividing by sqrt(1e-15) blows G up until it overflows float64 -- after
which residual is all zeros, sampling degenerates to uniform, and the anchor
choice is effectively random.

Run:  python -m pytest tests/test_rp_cholesky.py -q
      (or plain `python tests/test_rp_cholesky.py`)
"""
import os
import sys
import warnings
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np

GP_DIR = Path(__file__).resolve().parents[1] / 'src' / 'gpoed-compress' / 'hybrid_qoz_experiment'
sys.path.insert(0, str(GP_DIR))

from hybrid_qoz_gp import rp_cholesky_select, _matern52, get_coarse_grid  # noqa: E402


# Two regimes, both exercised deliberately.
#
# ROUGH (ls_xy=6 vs coarse spacing 4): the kernel is nearly full rank -- the
# best possible rank-k Nystrom error is already 0.343, so NO selection rule can
# do well. Useful for numerical-robustness checks, useless for judging pivot
# quality. This is close to what real FF-HEDM frames produce.
#
# SMOOTH (ls_xy=30): the spectrum decays fast (optimal rank-k error 0.0018), so
# a good pivot rule is clearly separable from a bad one. This is where quality
# is asserted.
ROUGH = dict(ls_xy=6.0, ls_z=3.0)
SMOOTH = dict(ls_xy=30.0, ls_z=15.0)


def _setup(ls_xy=6.0, ls_z=3.0, sig2=5600.0, n_side=16, nz=8):
    """A coarse grid and kernel scaled like real FF-HEDM data (sigma ~ 75 counts)."""
    dims = (nz, n_side * 4, n_side * 4)
    flat_idx, coords = get_coarse_grid(dims, 4)
    return coords.astype(np.float64), ls_xy, ls_z, sig2


def _nystrom_rel(K, idx):
    """Relative trace error of the Nystrom approximation on pivots `idx`."""
    Kpp = K[np.ix_(idx, idx)] + 1e-8 * np.eye(len(idx))
    Kxp = K[:, idx]
    return (np.trace(K) - np.trace(Kxp @ np.linalg.solve(Kpp, Kxp.T))) / np.trace(K)


def _optimal_rel(K, k):
    """Best achievable rank-k relative trace error (truncated eigendecomposition)."""
    ev = np.linalg.eigvalsh(K)[::-1]
    return ev[k:].sum() / ev.sum()


def test_no_overflow_or_nan():
    """Selection must not overflow float64, in either kernel regime."""
    for name, reg in (('rough', ROUGH), ('smooth', SMOOTH)):
        coords, lx, lz, s2 = _setup(**reg)
        n_anc = max(1, int(0.10 * len(coords)))
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                piv = rp_cholesky_select(coords, lx, lz, s2, n_anc)
        assert np.isfinite(piv).all(), name
        assert len(piv) == n_anc, name


def test_pivots_are_distinct():
    """A correct run drives residual[pivot] to ~0, so pivots are never reused.

    Under the double-subtraction bug the residual collapses to all-zero, the
    sampler falls back to uniform, and duplicates appear.
    """
    for name, reg in (('rough', ROUGH), ('smooth', SMOOTH)):
        coords, lx, lz, s2 = _setup(**reg)
        n_anc = max(1, int(0.10 * len(coords)))
        piv = rp_cholesky_select(coords, lx, lz, s2, n_anc)
        dupes = len(piv) - len(set(piv.tolist()))
        assert dupes == 0, (
            f'[{name}] {dupes} duplicate pivots out of {len(piv)} '
            '-- residual collapsed and sampling went uniform')


def test_nystrom_error_near_optimal():
    """Pivot quality, judged against the best achievable rank-k approximation.

    Asserted in the SMOOTH regime only: in the rough regime the optimal rank-k
    error is already 0.34, so the metric cannot separate a good rule from a bad
    one. The bound is relative to the optimum rather than an absolute constant,
    because the achievable floor depends entirely on the kernel's spectrum.
    """
    coords, lx, lz, s2 = _setup(**SMOOTH)
    n_anc = max(1, int(0.10 * len(coords)))
    K = _matern52(coords, coords, lx, lz, s2)

    rel = _nystrom_rel(K, rp_cholesky_select(coords, lx, lz, s2, n_anc))
    opt = _optimal_rel(K, n_anc)
    assert np.isfinite(rel)
    assert rel < 0.02, f'Nystrom relative trace error {rel:.4f} too large'
    assert rel < 6.0 * opt, (
        f'Nystrom error {rel:.5f} is {rel / opt:.1f}x the optimal {opt:.5f}')


def test_beats_random_selection():
    """Informed pivoting must beat uniformly random anchors on the same budget.

    In the smooth regime a working RPCholesky is comfortably ahead; the broken
    version was actually *worse* than random, which is what this pins down.
    """
    coords, lx, lz, s2 = _setup(**SMOOTH)
    n_anc = max(1, int(0.10 * len(coords)))
    K = _matern52(coords, coords, lx, lz, s2)

    rp = _nystrom_rel(K, rp_cholesky_select(coords, lx, lz, s2, n_anc))
    rng = np.random.default_rng(0)
    rnd = float(np.median([_nystrom_rel(K, rng.choice(len(coords), n_anc, replace=False))
                           for _ in range(5)]))
    assert rp < rnd, f'RPCholesky ({rp:.5f}) no better than random ({rnd:.5f})'


if __name__ == '__main__':
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn()
                print(f'PASS  {name}')
            except Exception as e:  # noqa: BLE001
                failures += 1
                print(f'FAIL  {name}: {type(e).__name__}: {e}')
    print(f'\n{failures} failure(s)')
    sys.exit(1 if failures else 0)
