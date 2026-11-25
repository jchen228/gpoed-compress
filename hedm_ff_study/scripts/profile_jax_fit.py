#!/usr/bin/env python3
"""
Why is the JAX GP pre-pass still ~45 s at n_coarse=8192?

The per-iteration micro-benchmark says a 2000-point fit should cost ~4 s, so
the remaining time is somewhere else. This counts objective calls, separates
JIT compile from steady-state, and times each phase of the pre-pass.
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
import hybrid_qoz_gp as H  # noqa: E402
from hybrid_qoz_gp import (get_coarse_grid, get_level1_grid,  # noqa: E402
                           rp_cholesky_select, gp_predict_mean)

DIMS, MS = (64, 2048, 2048), 32


def make_vals(coords, seed=0):
    rng = np.random.default_rng(seed)
    z, y, x = coords[:, 0], coords[:, 1], coords[:, 2]
    return (1890.0 + 60.0 * np.sin(x / 300.0) * np.cos(y / 250.0)
            + 20.0 * np.sin(z / 30.0) + rng.standard_normal(len(coords)) * 5.0)


def main():
    flat_idx, coords = get_coarse_grid(DIMS, MS)
    coords = coords.astype(np.float64)
    vals = make_vals(coords)
    n = len(coords)
    print(f'n_coarse={n}  max_fit_pts=2000 (fit subsamples)\n')

    for backend in ('numpy', 'jax'):
        # ── count objective evaluations by wrapping scipy.minimize ──────────
        import scipy.optimize as so
        calls = {'n': 0, 't': 0.0}
        orig = so.minimize

        def counting_minimize(fun, x0, **kw):
            def wrapped(x, *a, **k):
                calls['n'] += 1
                t0 = time.perf_counter()
                r = fun(x, *a, **k)
                calls['t'] += time.perf_counter() - t0
                return r
            return orig(wrapped, x0, **kw)

        so.minimize = counting_minimize
        H.fit_gp_hps.__globals__.setdefault('_patched', True)

        np.random.seed(1234)
        t0 = time.perf_counter()
        hp = H.fit_gp_hps(coords, vals, backend=backend)
        t_fit = time.perf_counter() - t0
        so.minimize = orig

        per = calls['t'] / max(calls['n'], 1)
        print(f'{backend:>6}: fit={t_fit:7.2f}s  objective calls={calls["n"]:>5}  '
              f'in-objective={calls["t"]:7.2f}s ({100*calls["t"]/t_fit:4.1f}%)  '
              f'per call={per*1e3:7.2f}ms  overhead={t_fit-calls["t"]:6.2f}s')

        if backend == 'jax':
            # steady-state cost excluding the first (compiling) call
            print(f'        -> first call likely includes JIT compile; '
                  f'remaining {calls["n"]-1} calls avg '
                  f'{(calls["t"]-per)/max(calls["n"]-1,1)*1e3:.2f}ms')

    # ── the rest of the pre-pass, all still NumPy ───────────────────────────
    print()
    np.random.seed(1234)
    hp = H.fit_gp_hps(coords, vals, backend='jax')
    n_anc = max(1, int(0.10 * n))
    t0 = time.perf_counter(); anc = rp_cholesky_select(coords, *hp, n_anc)
    t_rpc = time.perf_counter() - t0
    mask = np.ones(n, bool); mask[anc] = False
    t0 = time.perf_counter()
    gp_predict_mean(coords[anc], vals[anc], coords[mask], *hp)
    t_p0 = time.perf_counter() - t0
    l1_idx, l1_coords = get_level1_grid(DIMS, MS)
    t0 = time.perf_counter()
    gp_predict_mean(coords[anc], vals[anc], l1_coords.astype(np.float64), *hp)
    t_p1 = time.perf_counter() - t0
    print(f'rp_cholesky_select  {t_rpc:7.2f}s   (numpy)')
    print(f'predict L0 ({mask.sum():>6})  {t_p0:7.2f}s   (numpy)')
    print(f'predict L1 ({len(l1_idx):>6})  {t_p1:7.2f}s   (numpy)')
    print(f'non-fit total       {t_rpc+t_p0+t_p1:7.2f}s')


if __name__ == '__main__':
    main()
