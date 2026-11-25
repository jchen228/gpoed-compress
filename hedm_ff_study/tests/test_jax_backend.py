#!/usr/bin/env python3
"""
The numpy and jax backends of fit_gp_hps must agree.

They will not be bitwise identical -- float64 reassociation on GPU and
analytic vs finite-difference gradients send L-BFGS-B down slightly
different paths. What must hold is that the fitted hyperparameters are
close enough that downstream behaviour (anchor choice, GP predictions,
and ultimately compression ratio and bound compliance) is unchanged.

Run:  ./envs/jaxenv/bin/python tests/test_jax_backend.py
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
from hybrid_qoz_gp import (fit_gp_hps, get_coarse_grid, rp_cholesky_select,  # noqa: E402
                           gp_predict_mean)


def _case(dims, max_step, seed=0):
    flat_idx, coords = get_coarse_grid(dims, max_step)
    rng = np.random.default_rng(seed)
    # smooth field + noise, so the HPs are actually identifiable
    z, y, x = coords[:, 0], coords[:, 1], coords[:, 2]
    vals = (1890.0
            + 60.0 * np.sin(x / 300.0) * np.cos(y / 250.0)
            + 20.0 * np.sin(z / 30.0)
            + rng.standard_normal(len(coords)) * 5.0)
    return coords.astype(np.float64), vals


def _fit(coords, vals, backend):
    np.random.seed(1234)            # same restart draws for both backends
    t0 = time.perf_counter()
    hp = fit_gp_hps(coords, vals, backend=backend)
    return hp, time.perf_counter() - t0


def test_backends_agree():
    """Compare only the IDENTIFIABLE hyperparameters.

    ls_z is unidentifiable whenever the coarse grid spans a single z level
    (true for a 64-frame chunk at auto max_step=128: every dz is 0, so ls_z
    has no effect on the kernel at all and the NLL is exactly flat in it).
    Asserting agreement on a parameter the data cannot constrain tests
    nothing except which arbitrary point each optimiser happened to stop at.
    """
    for dims, ms in (((64, 2048, 2048), 128), ((180, 2048, 2048), 128)):
        coords, vals = _case(dims, ms)
        n = len(coords)
        n_z = len(np.unique(coords[:, 0]))
        hp_np, t_np = _fit(coords, vals, 'numpy')
        hp_jx, t_jx = _fit(coords, vals, 'jax')

        names = ['ls_xy', 'ls_z', 'sig2']
        checked = [0, 2] if n_z < 2 else [0, 1, 2]
        rel = {names[i]: abs(hp_np[i] - hp_jx[i]) / max(abs(hp_np[i]), 1e-30)
               for i in checked}
        print(f'  n={n:<5} z-levels={n_z}  numpy {t_np:7.2f}s  '
              f'jax {t_jx:6.2f}s  ({t_np / t_jx:5.1f}x)')
        for i, nm in enumerate(names):
            mark = '' if i in checked else '   (unidentifiable, not checked)'
            print(f'        {nm:<6} {hp_np[i]:.6g} / {hp_jx[i]:.6g}{mark}')
        print(f'        max rel diff over checked = {max(rel.values()):.3e}')
        assert max(rel.values()) < 0.05, (
            f'identifiable hyperparameters differ: {rel} at n={n}')


def test_downstream_predictions_agree():
    """What actually matters: the GP values that enter the level-0 array."""
    coords, vals = _case((64, 2048, 2048), 128)
    hp_np, _ = _fit(coords, vals, 'numpy')
    hp_jx, _ = _fit(coords, vals, 'jax')

    n_anc = max(1, int(0.10 * len(coords)))
    preds = []
    for hp in (hp_np, hp_jx):
        anc = rp_cholesky_select(coords, *hp, n_anc)
        mask = np.ones(len(coords), bool); mask[anc] = False
        preds.append(gp_predict_mean(coords[anc], vals[anc], coords[mask], *hp))

    # predictions enter a quantiser, so what matters is magnitude vs the
    # error bound, not bitwise equality
    d = np.abs(preds[0] - preds[1]).max()
    scale = float(vals.max() - vals.min())
    print(f'  max |Δprediction| = {d:.4g} counts  ({100 * d / scale:.3f}% of range)')
    assert d < 0.5, f'level-0 predictions differ by {d:.4g} counts'


def test_jax_is_float64():
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    assert jnp.zeros(1).dtype == jnp.float64, 'JAX is not in x64 mode'
    print('  jax dtype = float64 OK')


if __name__ == '__main__':
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            print(f'{name}:')
            try:
                fn()
                print('  PASS\n')
            except Exception as e:  # noqa: BLE001
                failures += 1
                print(f'  FAIL: {type(e).__name__}: {e}\n')
    print(f'{failures} failure(s)')
    sys.exit(1 if failures else 0)
