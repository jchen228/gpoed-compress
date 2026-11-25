#!/usr/bin/env python3
"""
Where does the GP time actually go?

Breaks HybridQoZGP's GP pre-pass into its three components at the n_coarse
values that occur in practice (144 Miranda, 256/512/2048 HEDM auto, 8192
max_step=32) so a GPU port targets the part that dominates rather than the
part that looks expensive.
"""
import os
import sys
import time
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np

GP = Path(__file__).resolve().parents[1] / 'src' / 'gpoed-compress' / 'hybrid_qoz_experiment'
sys.path.insert(0, str(GP))
from hybrid_qoz_gp import (fit_gp_hps, rp_cholesky_select, gp_predict_mean,  # noqa: E402
                           get_coarse_grid, get_level1_grid, _matern52)


def timeit(fn, *a, **k):
    t0 = time.perf_counter()
    out = fn(*a, **k)
    return out, time.perf_counter() - t0


def bench(dims, max_step, anchor_frac=0.10, label=''):
    flat_idx, coords = get_coarse_grid(dims, max_step)
    n = len(flat_idx)
    coords = coords.astype(np.float64)
    rng = np.random.default_rng(0)
    vals = rng.standard_normal(n) * 75.0 + 1890.0

    (lx, lz, s2), t_fit = timeit(fit_gp_hps, coords, vals)
    n_anc = max(1, int(anchor_frac * n))
    anc, t_rpc = timeit(rp_cholesky_select, coords, lx, lz, s2, n_anc)

    # non-anchor coarse prediction
    mask = np.ones(n, bool); mask[anc] = False
    _, t_pred0 = timeit(gp_predict_mean, coords[anc], vals[anc], coords[mask],
                        lx, lz, s2)

    # level-1 midpoints (the big prediction set)
    try:
        l1_idx, l1_coords = get_level1_grid(dims, max_step)
        n_l1 = len(l1_idx)
        _, t_pred1 = timeit(gp_predict_mean, coords[anc], vals[anc],
                            l1_coords.astype(np.float64), lx, lz, s2)
    except Exception as e:  # noqa: BLE001
        n_l1, t_pred1 = 0, float('nan')
        print('   level-1 skipped:', e)

    tot = t_fit + t_rpc + t_pred0 + t_pred1
    print(f'{label:<26} n_coarse={n:>5} anchors={n_anc:>5} n_L1={n_l1:>7} | '
          f'fit={t_fit:>7.2f}s ({100*t_fit/tot:>4.1f}%)  '
          f'rpchol={t_rpc:>7.2f}s ({100*t_rpc/tot:>4.1f}%)  '
          f'predL0={t_pred0:>6.2f}s ({100*t_pred0/tot:>4.1f}%)  '
          f'predL1={t_pred1:>7.2f}s ({100*t_pred1/tot:>4.1f}%)  | '
          f'total={tot:>7.2f}s', flush=True)
    return dict(n=n, n_anc=n_anc, n_l1=n_l1, fit=t_fit, rpc=t_rpc,
                pred0=t_pred0, pred1=t_pred1, total=tot)


if __name__ == '__main__':
    print('BLAS threads =', os.environ.get('OMP_NUM_THREADS'), '\n')
    cases = [
        ((256, 384, 384), 64, 'Miranda (n=144)'),
        ((64, 2048, 2048), 128, 'HEDM 64fr auto (n=256)'),
        ((180, 2048, 2048), 128, 'HEDM 180fr auto (n=512)'),
        ((128, 2048, 2048), 64, 'HEDM 128fr auto (n=2048)'),
        ((64, 2048, 2048), 32, 'HEDM max_step=32 (n=8192)'),
    ]
    for dims, ms, lab in cases:
        bench(dims, ms, label=lab)
