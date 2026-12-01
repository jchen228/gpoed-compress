#!/usr/bin/env python3
"""
Can the GP hybrid work on 2-D slices (slicewise compression)?

Exercises every GP stage on a single 2048x2048 frame and reports which ones
survive, then does an end-to-end compress/decompress and checks the bound.
Also tests the JAX backend, whose kernel indexes three coordinate columns and
is expected to fail on 2-D input.
"""
import os
import sys
import traceback
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GP = ROOT / 'src' / 'gpoed-compress' / 'hybrid_qoz_experiment'
sys.path.insert(0, str(GP))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'share'))

import hybrid_qoz_gp as H
import ge5io
import smoke_hybrid as sh

D = ROOT / 'data'
GE5 = D / 'park_ss_ff_270MPa_000510.edf.ge5'
DARK = D / 'park_ss_ff_270MPa_000510.edf.dark'


def step(name, fn):
    try:
        out = fn()
        print(f'  OK    {name}: {out}')
        return True, out
    except Exception as e:                                   # noqa: BLE001
        print(f'  FAIL  {name}: {type(e).__name__}: {str(e)[:110]}')
        return False, None


def main():
    dark = ge5io.read_dark(str(DARK))
    mm, n = ge5io.open_ge5(str(GE5))
    frame = np.ascontiguousarray(mm[720], dtype=np.float32) - dark
    dims2 = frame.shape                       # (2048, 2048)
    print(f'single frame {dims2}  {frame.nbytes/2**20:.0f} MiB  '
          f'mean={frame.mean():.2f} std={frame.std():.2f}\n')

    h = H.HybridQoZGP(qoz_bin=str(sh.QOZ_HYBRID), anchor_frac=0.10,
                      max_step=0, gp_levels=2)
    ms = h._effective_max_step(dims2)
    print(f'--- GP stages on 2-D (auto max_step={ms}) ---')

    ok, cg = step('get_coarse_grid',
                  lambda: (lambda r: f'n_coarse={len(r[0])} coords.shape={r[1].shape}')
                  (H.get_coarse_grid(dims2, ms)))
    flat_idx, coords = H.get_coarse_grid(dims2, ms)
    coords = coords.astype(np.float64)
    vals = frame.ravel()[flat_idx].astype(np.float64)

    step('_matern52 (2-D coords)',
         lambda: f'K.shape={H._matern52(coords, coords, 20.0, 8.0, 100.0).shape}')

    ok_fit, hp = step('fit_gp_hps backend=numpy',
                      lambda: tuple(round(v, 4) for v in
                                    H.fit_gp_hps(coords, vals, backend='numpy')))
    step('fit_gp_hps backend=jax',
         lambda: tuple(round(v, 4) for v in
                       H.fit_gp_hps(coords, vals, backend='jax')))

    if ok_fit:
        hp = H.fit_gp_hps(coords, vals, backend='numpy')
        n_anc = max(1, int(0.10 * len(coords)))
        step('rp_cholesky_select',
             lambda: f'{len(H.rp_cholesky_select(coords, *hp, n_anc))} anchors')
        anc = H.rp_cholesky_select(coords, *hp, n_anc)
        mask = np.ones(len(coords), bool); mask[anc] = False
        step('gp_predict_mean',
             lambda: f'{H.gp_predict_mean(coords[anc], vals[anc], coords[mask], *hp).shape}')

    step('get_level1_grid',
         lambda: (lambda r: f'{len(r[0])} midpoints '
                            f'{"(EMPTY -> level-1 disabled)" if len(r[0])==0 else ""}')
         (H.get_level1_grid(dims2, ms)))

    print('\n--- end-to-end, 2-D slice ---')
    import tempfile
    dr = float(frame.max() - frame.min())
    for eb in (1.0, 8.0):
        eb_rel = eb / dr
        with tempfile.TemporaryDirectory() as td:
            mp = sh.run_plain(frame, eb, td)
            if 'error' in mp:
                print(f'  eb={eb:g} plain  ERROR {mp["error"][:80]}')
            else:
                print(f'  eb={eb:g} plain   CR={mp["cr"]:8.2f}  PSNR={mp["psnr"]:6.2f}  '
                      f'bound={mp["bound_ok"]}  tc={mp["comp_time"]:.2f}s')
            try:
                mh = sh.run_hybrid(frame, eb_rel, td, 0.10, 0, 2)
                if 'error' in mh:
                    print(f'  eb={eb:g} hybrid ERROR {mh["error"][:80]}')
                else:
                    print(f'  eb={eb:g} hybrid  CR={mh["cr"]:8.2f}  PSNR={mh["psnr"]:6.2f}  '
                          f'bound={mh["bound_ok"]}  tc={mh["comp_time"]:.2f}s  '
                          f'n_coarse={mh.get("n_coarse")} anchors={mh.get("n_anchors")}')
            except Exception:                                # noqa: BLE001
                print(f'  eb={eb:g} hybrid RAISED:')
                traceback.print_exc(limit=3)
    return 0


if __name__ == '__main__':
    sys.exit(main())
