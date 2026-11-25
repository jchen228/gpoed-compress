#!/usr/bin/env python3
"""
JAX vs torch vs current NumPy for the fit_gp_hps inner loop.

The metric that matters is cost per L-BFGS-B ITERATION, not per NLL call:
scipy is currently invoked without `jac`, so it finite-differences 4
hyperparameters => 5 NLL evaluations per iteration. Analytic gradients make
that 1 value_and_grad call.

CRITICAL: JAX defaults to float32. The error bound depends on float64
arithmetic, so x64 is enabled before anything else is imported/traced; a
silent float32 run would break the bound.
"""
import os
import sys
import time

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import jax
jax.config.update('jax_enable_x64', True)      # MUST precede any tracing
import jax.numpy as jnp
import numpy as np

N_HP = 4          # ls_xy, ls_z, sig2, jitter  -> 4 extra evals for fwd-diff
FD_EVALS = N_HP + 1


# ── reference NumPy NLL (what fit_gp_hps does today) ────────────────────────
def matern52_np(a, b, lxy, lz, s2):
    d = np.sqrt(((a[:, None, :2] - b[None, :, :2]) ** 2).sum(-1) / lxy ** 2
                + (a[:, None, 2] - b[None, :, 2]) ** 2 / lz ** 2)
    r5 = np.sqrt(5.0) * d
    return s2 * (1 + r5 + r5 ** 2 / 3.0) * np.exp(-r5)


def nll_np(theta, c, v):
    lxy, lz, s2, jit = np.exp(theta)
    K = matern52_np(c, c, lxy, lz, s2) + (jit + 1e-6) * np.eye(len(c))
    L = np.linalg.cholesky(K)
    alp = np.linalg.solve(L.T, np.linalg.solve(L, v))
    return 0.5 * (v @ alp + 2.0 * np.log(np.diag(L)).sum())


# ── JAX version ─────────────────────────────────────────────────────────────
def matern52_j(a, b, lxy, lz, s2):
    d = jnp.sqrt(((a[:, None, :2] - b[None, :, :2]) ** 2).sum(-1) / lxy ** 2
                 + (a[:, None, 2] - b[None, :, 2]) ** 2 / lz ** 2 + 1e-30)
    r5 = jnp.sqrt(5.0) * d
    return s2 * (1 + r5 + r5 ** 2 / 3.0) * jnp.exp(-r5)


def nll_j(theta, c, v):
    lxy, lz, s2, jit = jnp.exp(theta)
    K = matern52_j(c, c, lxy, lz, s2) + (jit + 1e-6) * jnp.eye(c.shape[0])
    L = jnp.linalg.cholesky(K)
    alp = jax.scipy.linalg.cho_solve((L, True), v)
    return 0.5 * (v @ alp + 2.0 * jnp.log(jnp.diag(L)).sum())


vg_j = jax.jit(jax.value_and_grad(nll_j))


def main():
    print(f'jax {jax.__version__}  x64={jax.config.jax_enable_x64}  '
          f'device={jax.devices()[0]}\n')
    rng = np.random.default_rng(0)
    theta = np.log(np.array([20.0, 8.0, 5600.0, 1e-4]))

    print(f"{'n':>6} {'NumPy iter':>12} {'JAX iter':>10} {'speedup':>9} "
          f"{'|Δnll|':>11} {'|Δgrad|∞':>11} {'bitwise det':>12}")
    for n in (144, 256, 512, 1024, 2000):
        c = rng.random((n, 3)) * np.array([64.0, 64.0, 16.0])
        v = rng.standard_normal(n) * 75.0
        reps = 20 if n <= 512 else 5

        # NumPy: one L-BFGS iteration == FD_EVALS forward NLLs
        f_np = nll_np(theta, c, v)
        t0 = time.perf_counter()
        for _ in range(reps):
            for _ in range(FD_EVALS):
                nll_np(theta, c, v)
        t_np = (time.perf_counter() - t0) / reps

        cj, vj, tj = jnp.asarray(c), jnp.asarray(v), jnp.asarray(theta)
        f_j, g_j = vg_j(tj, cj, vj)
        f_j.block_until_ready()                      # compile + warm
        t0 = time.perf_counter()
        for _ in range(reps):
            f2, g2 = vg_j(tj, cj, vj)
            g2.block_until_ready()
        t_j = (time.perf_counter() - t0) / reps

        # finite-difference gradient for correctness check
        g_fd = np.empty(4)
        for i in range(4):
            h = 1e-6 * max(abs(theta[i]), 1.0)
            tp = theta.copy(); tp[i] += h
            tm = theta.copy(); tm[i] -= h
            g_fd[i] = (nll_np(tp, c, v) - nll_np(tm, c, v)) / (2 * h)

        a = float(vg_j(tj, cj, vj)[0]); b = float(vg_j(tj, cj, vj)[0])
        det = 'YES' if a.hex() == b.hex() else 'NO'

        print(f'{n:>6} {t_np*1e3:>11.2f}ms {t_j*1e3:>9.2f}ms {t_np/t_j:>8.1f}x '
              f'{abs(f_np - float(f_j)):>11.3e} '
              f'{np.abs(g_fd - np.asarray(g_j)).max():>11.3e} {det:>12}')

    print(f'\nOne L-BFGS-B iteration = {FD_EVALS} NumPy NLLs (forward '
          f'differences over {N_HP} hyperparameters) vs 1 JAX value_and_grad.')
    print('dtype check:', jnp.zeros(1).dtype, '(must be float64)')


if __name__ == '__main__':
    main()
