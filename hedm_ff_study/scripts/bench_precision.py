#!/usr/bin/env python3
"""
Mixed precision for the GP: is there anything to gain?

Prediction (Robert's suggestion is worth testing, but): at n <= 2000 the H200 is
LATENCY-bound on this kernel -- GPU NLL time was nearly flat from n=144 (0.44ms)
to n=2000 (1.72ms) while CPU grew as n^3. Lower precision helps compute-bound
work; it does little when you are launch-latency-bound. This measures it.

Precision safety, by stage:
  fit_gp_hps         -- needs a GOOD optimum, not a reproducible one. Safe to
                        run in float32: the fitted HPs are stored in the header
                        and reused verbatim at decompression.
  rp_cholesky_select -- runs only at compression; anchors are stored as indices.
                        Safe.
  gp_predict_mean    -- produces the level-0 values that enter the bitstream and
                        MUST be regenerated identically at decompression.
                        Keep float64.
"""
import os
import sys
import time

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np


def make_nll(dtype, tf32=False):
    jax.config.update('jax_default_matmul_precision',
                      'float32' if tf32 else 'highest')

    def nll(theta, c, v):
        lx, lz, s2, jit = jnp.exp(theta)
        lx = jnp.maximum(lx, 1e-10); lz = jnp.maximum(lz, 1e-10)
        dz = (c[:, 0:1] - c[None, :, 0].T.reshape(1, -1)) / lz
        dy = (c[:, 1:2] - c[None, :, 1].T.reshape(1, -1)) / lx
        dx = (c[:, 2:3] - c[None, :, 2].T.reshape(1, -1)) / lx
        r = jnp.sqrt(dz ** 2 + dy ** 2 + dx ** 2 + 1e-30)
        s5r = jnp.sqrt(5.0) * r
        K = s2 * (1.0 + s5r + 5.0 / 3.0 * r ** 2) * jnp.exp(-s5r)
        K = K + (jit + 1e-6) * jnp.eye(c.shape[0], dtype=K.dtype)
        L = jnp.linalg.cholesky(K)
        alp = jax.scipy.linalg.cho_solve((L, True), v)
        return 0.5 * (v @ alp + 2.0 * jnp.log(jnp.diag(L)).sum())

    return jax.jit(jax.value_and_grad(nll))


def main():
    print(f'jax {jax.__version__}  device={jax.devices()[0]}\n')
    rng = np.random.default_rng(0)
    theta64 = np.log(np.array([20.0, 8.0, 5600.0, 1e-4]))

    configs = [('float64', np.float64, False),
               ('float32', np.float32, False),
               ('float32+tf32', np.float32, True)]

    print(f"{'n':>6} " + ' '.join(f'{c[0]:>14}' for c in configs)
          + f" | {'f32 speedup':>12} {'rel err (val)':>14} {'rel err (grad)':>15}")
    for n in (256, 512, 1024, 2000, 4096):
        c64 = rng.random((n, 3)) * np.array([64.0, 64.0, 16.0])
        v64 = rng.standard_normal(n) * 75.0
        reps = 20 if n <= 1024 else 5
        res, ref = {}, None
        for name, dt, tf32 in configs:
            vg = make_nll(dt, tf32)
            c = jnp.asarray(c64, dtype=dt)
            v = jnp.asarray(v64, dtype=dt)
            th = jnp.asarray(theta64, dtype=dt)
            f, g = vg(th, c, v); f.block_until_ready()
            t0 = time.perf_counter()
            for _ in range(reps):
                f, g = vg(th, c, v)
                g.block_until_ready()
            res[name] = ((time.perf_counter() - t0) / reps,
                         float(f), np.asarray(g, dtype=np.float64))
            if ref is None:
                ref = res[name]
        t64 = res['float64'][0]
        t32 = res['float32'][0]
        rel_v = abs(res['float32'][1] - ref[1]) / max(abs(ref[1]), 1e-30)
        rel_g = (np.abs(res['float32'][2] - ref[2]).max()
                 / max(np.abs(ref[2]).max(), 1e-30))
        times = ' '.join(f'{res[c[0]][0]*1e3:>13.2f}m' for c in configs)
        print(f'{n:>6} {times} | {t64/t32:>11.2f}x {rel_v:>14.2e} {rel_g:>15.2e}')

    print('\nTimes are ms per value+grad evaluation. "rel err" compares '
          'float32 against the float64 reference.')


if __name__ == '__main__':
    main()
