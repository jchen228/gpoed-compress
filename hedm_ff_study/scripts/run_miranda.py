#!/usr/bin/env python3
"""
Plain QoZ vs Hybrid-QoZ(GP) on SDRBench Miranda (256x384x384).

A second, physically unrelated dataset: a smooth turbulent-mixing simulation
field, in contrast to the sparse-peak FF-HEDM detector data. Included mainly
for timing comparison across data types.

Source files are float64 (.d64); cast to float32 because HybridQoZGP's
pipeline is float32 throughout. The cast error is 1.2e-7 == 6e-6 % of the
data range, far below any bound tested here.
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import smoke_hybrid as sh  # pins BLAS threads before numpy

import numpy as np

DIMS = (256, 384, 384)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='/storage/vhebbur/github/QoZ/data/miranda')
    ap.add_argument('--field', default='density')
    ap.add_argument('--ebs', nargs='+', type=float,
                    default=[1e-4, 5e-4, 1e-3, 5e-3, 1e-2],
                    help='RELATIVE error bounds (Miranda convention)')
    ap.add_argument('--anchor-frac', type=float, default=0.10)
    ap.add_argument('--max-step', type=int, default=0)
    ap.add_argument('--gp-levels', type=int, default=2)
    ap.add_argument('--methods', nargs='+', default=['plain', 'hybrid'])
    ap.add_argument('--json', default=None)
    a = ap.parse_args()

    f = Path(a.dir) / f'{a.field}.d64'
    if not f.exists():
        sys.exit(f'missing {f}')

    t0 = time.time()
    data = np.fromfile(f, dtype=np.float64).reshape(DIMS).astype(np.float32)
    dr = float(data.max() - data.min())
    print(f'Miranda {a.field} {DIMS}  {data.nbytes / 2**20:.0f} MiB  '
          f'range=[{data.min():.4f}, {data.max():.4f}]  dr={dr:.4f}  '
          f'read={time.time() - t0:.1f}s', flush=True)

    rows = []
    with tempfile.TemporaryDirectory() as tmpd:
        for eb_rel in a.ebs:
            eb_abs = eb_rel * dr
            print(f'\n=== eb_rel={eb_rel:g}  (eb_abs={eb_abs:.4g}) ===', flush=True)
            for meth in a.methods:
                if meth == 'plain':
                    m = sh.run_plain(data, eb_abs, tmpd)
                else:
                    m = sh.run_hybrid(data, eb_rel, tmpd, a.anchor_frac,
                                      a.max_step, a.gp_levels)
                m.update(method=meth, eb_rel=eb_rel, eb_abs_requested=eb_abs,
                         shape=list(DIMS), kind='miranda', field=a.field)
                rows.append(m)
                if 'error' in m:
                    print(f'  {meth:7s} ERROR: {m["error"]}', flush=True)
                else:
                    print(f'  {meth:7s} CR={m["cr"]:8.2f}x  PSNR={m["psnr"]:7.2f}dB  '
                          f'maxerr={m["max_err"]:10.4g}  bound_ok={m["bound_ok"]}  '
                          f'tc={m["comp_time"]:7.2f}s  td={m["decomp_time"]:6.2f}s',
                          flush=True)

    ok = [r for r in rows if 'error' not in r]
    print(f'\n=== {len(ok)}/{len(rows)} succeeded; bound respected in '
          f'{sum(r["bound_ok"] for r in ok)}/{len(ok)} ===')
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=2))
        print(f'wrote {a.json}')
    return 0 if ok and len(ok) == len(rows) and all(r['bound_ok'] for r in ok) else 1


if __name__ == '__main__':
    sys.exit(main())
