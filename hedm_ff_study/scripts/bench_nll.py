#!/usr/bin/env python3
"""
Micro-benchmark: the inner NLL evaluation of fit_gp_hps, CPU vs GPU.

fit_gp_hps is 98-100% of the GP cost, and its cost is ~entirely repeated
evaluation of
      K = matern52(c, c, ...);  L = cholesky(K);  solve;  logdet
inside scipy's L-BFGS-B. This measures one such evaluation at the n that
occur in practice, so we can predict a port's payoff before writing it.

Also checks float64 determinism on GPU: the error bound depends on
decompression regenerating bitwise-identical level-0 values.
"""
import os
import sys
import time

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np
import torch


def matern52_np(a, b, lxy, lz, s2):
    d = np.sqrt(((a[:, None, :2] - b[None, :, :2]) ** 2).sum(-1) / lxy ** 2
                + (a[:, None, 2] - b[None, :, 2]) ** 2 / lz ** 2)
    r5 = np.sqrt(5.0) * d
    return s2 * (1 + r5 + r5 ** 2 / 3.0) * np.exp(-r5)


def matern52_t(a, b, lxy, lz, s2):
    d = torch.sqrt(((a[:, None, :2] - b[None, :, :2]) ** 2).sum(-1) / lxy ** 2
                   + (a[:, None, 2] - b[None, :, 2]) ** 2 / lz ** 2)
    r5 = np.sqrt(5.0) * d
    return s2 * (1 + r5 + r5 ** 2 / 3.0) * torch.exp(-r5)


def nll_np(c, v, lxy, lz, s2):
    K = matern52_np(c, c, lxy, lz, s2) + 1e-6 * np.eye(len(c))
    L = np.linalg.cholesky(K)
    alp = np.linalg.solve(L.T, np.linalg.solve(L, v))
    return 0.5 * (v @ alp + 2.0 * np.log(np.diag(L)).sum())


def nll_t(c, v, lxy, lz, s2):
    K = matern52_t(c, c, lxy, lz, s2) + 1e-6 * torch.eye(len(c), dtype=c.dtype,
                                                         device=c.device)
    L = torch.linalg.cholesky(K)
    alp = torch.cholesky_solve(v[:, None], L)[:, 0]
    return 0.5 * (v @ alp + 2.0 * torch.log(torch.diagonal(L)).sum())


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'torch {torch.__version__}  device={dev}  '
          f'{torch.cuda.get_device_name(0) if dev == "cuda" else ""}\n')
    print(f"{'n':>6} {'CPU/eval':>10} {'GPU/eval':>10} {'speedup':>9} "
          f"{'|Δnll| cpu-gpu':>15} {'GPU bitwise det.':>17}")
    rng = np.random.default_rng(0)
    for n in (144, 256, 512, 1024, 2000):
        c = rng.random((n, 3)) * np.array([64.0, 64.0, 16.0])
        v = rng.standard_normal(n) * 75.0
        reps = 20 if n <= 512 else 5

        nll_np(c, v, 20.0, 8.0, 5600.0)                      # warm
        t0 = time.perf_counter()
        for _ in range(reps):
            r_cpu = nll_np(c, v, 20.0, 8.0, 5600.0)
        t_cpu = (time.perf_counter() - t0) / reps

        ct = torch.tensor(c, dtype=torch.float64, device=dev)
        vt = torch.tensor(v, dtype=torch.float64, device=dev)
        r_gpu = nll_t(ct, vt, 20.0, 8.0, 5600.0)             # warm
        if dev == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            r_gpu = nll_t(ct, vt, 20.0, 8.0, 5600.0)
        if dev == 'cuda':
            torch.cuda.synchronize()
        t_gpu = (time.perf_counter() - t0) / reps

        # determinism: identical inputs must give bitwise-identical output
        a = nll_t(ct, vt, 20.0, 8.0, 5600.0).item()
        b = nll_t(ct, vt, 20.0, 8.0, 5600.0).item()
        det = 'YES' if a.hex() == b.hex() else 'NO'

        print(f'{n:>6} {t_cpu*1e3:>9.2f}ms {t_gpu*1e3:>9.2f}ms '
              f'{t_cpu/t_gpu:>8.1f}x {abs(r_cpu - r_gpu.item()):>15.3e} {det:>17}')

    print('\nNote: a full fit is ~1500-4500 of these evaluations '
          '(3 restarts x <=300 L-BFGS iters x finite-difference gradient).')


if __name__ == '__main__':
    main()
