#!/usr/bin/env python3
"""
Complex-step verification of the JAX analytic gradient of the GP NLL.

Real finite differences lose accuracy to subtractive cancellation, which is
why the naive check showed |Δgrad| ~ 4e2 (the gradient magnitude is ~3e7, so
that was ~1e-5 relative -- an FD artifact, not a JAX error).

The complex-step derivative
        f'(x) = Im( f(x + i·h) ) / h
has NO subtraction, so h can be 1e-20 and the result is accurate to machine
precision. It requires the analytic continuation of f, which means every
operation must avoid conjugation:
  * numpy's cholesky/solve would use the HERMITIAN (conjugating) versions,
    which are NOT the analytic continuation -- so a complex-safe Cholesky is
    implemented here by hand (transpose, never conjugate-transpose).
  * `@` / np.dot do not conjugate (unlike np.vdot), so they are safe.
"""
import os
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from scipy.linalg import solve_triangular

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_jax import vg_j  # noqa: E402  (jitted value_and_grad of the NLL)


def cholesky_cstep(K):
    """Complex-step-safe Cholesky: K = L @ L.T  (transpose, never conj)."""
    n = K.shape[0]
    L = np.zeros((n, n), dtype=K.dtype)
    for i in range(n):
        if i:
            # forward substitution: L[:i,:i] @ x = K[i,:i]
            L[i, :i] = solve_triangular(L[:i, :i], K[i, :i], lower=True,
                                        check_finite=False)
        L[i, i] = np.sqrt(K[i, i] - L[i, :i] @ L[i, :i])
    return L


def nll_cstep(theta, c, v):
    """NLL built only from conjugation-free operations."""
    lxy, lz, s2, jit = np.exp(theta)
    d2 = (((c[:, None, :2] - c[None, :, :2]) ** 2).sum(-1) / lxy ** 2
          + (c[:, None, 2] - c[None, :, 2]) ** 2 / lz ** 2)
    d = np.sqrt(d2 + 1e-30)
    r5 = np.sqrt(5.0) * d
    K = s2 * (1 + r5 + r5 ** 2 / 3.0) * np.exp(-r5)
    K = K + (jit + 1e-6) * np.eye(len(c), dtype=K.dtype)
    L = cholesky_cstep(K)
    y = solve_triangular(L, v, lower=True, check_finite=False)
    alp = solve_triangular(L.T, y, lower=False, check_finite=False)
    return 0.5 * (v @ alp + 2.0 * np.log(np.diag(L)).sum())


def main():
    print('Complex-step gradient check of the JAX NLL gradient')
    print(f'jax {jax.__version__}  x64={jax.config.jax_enable_x64}\n')
    rng = np.random.default_rng(0)
    theta = np.log(np.array([20.0, 8.0, 5600.0, 1e-4]))
    H = 1e-20          # no cancellation, so this can be absurdly small

    for n in (128, 256, 512):
        c = rng.random((n, 3)) * np.array([64.0, 64.0, 16.0])
        v = rng.standard_normal(n) * 75.0

        g_jax = np.asarray(vg_j(jnp.asarray(theta), jnp.asarray(c),
                                jnp.asarray(v))[1])

        g_cs = np.empty(4)
        for i in range(4):
            tp = theta.astype(np.complex128).copy()
            tp[i] += 1j * H
            g_cs[i] = nll_cstep(tp, c, v).imag / H

        absd = np.abs(g_jax - g_cs)
        rel = absd / np.maximum(np.abs(g_cs), 1e-30)
        print(f'n={n}')
        print(f'  {"param":<8}{"JAX":>18}{"complex-step":>20}{"rel err":>13}')
        for i, nm in enumerate(('ls_xy', 'ls_z', 'sig2', 'jitter')):
            print(f'  {nm:<8}{g_jax[i]:>18.10e}{g_cs[i]:>20.10e}{rel[i]:>13.2e}')
        print(f'  max abs diff {absd.max():.3e} | max rel diff {rel.max():.3e}'
              f' | grad scale {np.abs(g_cs).max():.3e}')
        ok = rel.max() < 1e-9
        print(f'  => {"PASS" if ok else "FAIL"} (tolerance 1e-9 relative)\n')


if __name__ == '__main__':
    main()
