#!/usr/bin/env python3
"""
Why does the GP hybrid return NaN on Isabel CLOUDf48?

Five slicewise hybrid runs produced max_err = nan. CLOUD is a sparse,
near-all-zero field (range 0.00205, values ~1e-5), which is the closest
SDRBench analogue to our dark-subtracted HEDM data -- so a failure here is
not an exotic corner case, it is the regime we care about.

Walks each GP stage on a single CLOUD slice and reports the first one that
produces a non-finite value.
"""
import os
import sys
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src' / 'gpoed-compress' / 'hybrid_qoz_experiment'))
import hybrid_qoz_gp as H


def chk(name, arr):
    a = np.asarray(arr, dtype=np.float64)
    bad = (~np.isfinite(a)).sum()
    flag = 'NON-FINITE' if bad else 'ok'
    rng = (f'[{np.nanmin(a):.4g}, {np.nanmax(a):.4g}]' if a.size else '[]')
    print(f'  {name:<26} {flag:>11}  n_bad={bad:<8} range={rng}')
    return bad == 0


def main():
    vol = np.fromfile(ROOT / 'data' / 'isabel' / 'CLOUDf48.bin.f32',
                      dtype=np.float32).reshape(100, 500, 500)
    for label, data in (('CLOUD slice 50 (2-D)', vol[50]),
                        ('CLOUD 32 slices (3-D)', vol[34:66])):
        print(f'\n=== {label} shape={data.shape} ===')
        print(f'  min={data.min():.6g} max={data.max():.6g} '
              f'range={data.max()-data.min():.6g} '
              f'mean={data.mean():.6g} std={data.std():.6g} '
              f'zeros={100*(data==0).mean():.2f}%')

        h = H.HybridQoZGP(qoz_bin='unused', anchor_frac=0.10, max_step=0,
                          gp_levels=2)
        ms = h._effective_max_step(data.shape)
        flat, coords = H.get_coarse_grid(data.shape, ms)
        coords = coords.astype(np.float64)
        vals = data.ravel()[flat].astype(np.float64)
        print(f'  max_step={ms}  n_coarse={len(flat)}')
        chk('coarse values', vals)
        print(f'  coarse: std={vals.std():.6g}  '
              f'all-identical={bool(np.all(vals == vals[0]))}')

        try:
            hp = H.fit_gp_hps(coords, vals, backend='numpy')
            print(f'  fitted hp: ls_xy={hp[0]:.6g} ls_z={hp[1]:.6g} '
                  f'sig2={hp[2]:.6g}')
            if not chk('hyperparameters', np.array(hp)):
                continue
        except Exception as e:                                # noqa: BLE001
            print(f'  fit_gp_hps RAISED {type(e).__name__}: {str(e)[:90]}')
            continue

        n_anc = max(1, int(0.10 * len(coords)))
        try:
            anc = H.rp_cholesky_select(coords, *hp, n_anc)
            chk('anchor indices', anc)
            print(f'  unique anchors: {len(set(anc.tolist()))}/{len(anc)}')
        except Exception as e:                                # noqa: BLE001
            print(f'  rp_cholesky_select RAISED {type(e).__name__}: {str(e)[:90]}')
            continue

        mask = np.ones(len(coords), bool); mask[anc] = False
        try:
            pred = H.gp_predict_mean(coords[anc], vals[anc], coords[mask], *hp)
            chk('GP posterior mean', pred)
        except Exception as e:                                # noqa: BLE001
            print(f'  gp_predict_mean RAISED {type(e).__name__}: {str(e)[:90]}')


if __name__ == '__main__':
    main()
