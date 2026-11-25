#!/usr/bin/env python3
"""
Plain QoZ vs Hybrid-QoZ(GP) on REAL GE5 far-field HEDM frames.

GE5 layout: fixed header (default 8192 B) then uint16 frames, 2048x2048,
treated as a 3-D volume (nFrames, ny, nx). Verified by
    (filesize - header) % (ny*nx*2) == 0

Error bounds are given in ABSOLUTE DETECTOR COUNTS (as in the handoff README),
and converted to the relative bound HybridQoZGP expects via the chunk's own
data range -- the same range the hybrid computes internally, so the resulting
absolute bound matches exactly.
"""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import smoke_hybrid as sh  # sets BLAS threads before numpy; provides run_plain/run_hybrid

import numpy as np


def open_ge5(path, header, ny, nx):
    size = os.path.getsize(path)
    fb = ny * nx * 2
    if (size - header) % fb != 0:
        raise SystemExit(
            f'header {header} inconsistent: (size-{header}) % {fb} = '
            f'{(size - header) % fb}. Try a different --header.')
    n = (size - header) // fb
    mm = np.memmap(path, dtype=np.uint16, mode='r', offset=header,
                   shape=(n, ny, nx))
    return mm, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ge5')
    ap.add_argument('--header', type=int, default=8192)
    ap.add_argument('--ny', type=int, default=2048)
    ap.add_argument('--nx', type=int, default=2048)
    ap.add_argument('--start', type=int, default=688, help='first frame of chunk')
    ap.add_argument('--nframes', type=int, default=64, help='frames per chunk')
    ap.add_argument('--ebs', nargs='+', type=float,
                    default=[0.5, 1, 2, 4, 8, 16, 32],
                    help='absolute error bounds in detector counts')
    ap.add_argument('--anchor-frac', type=float, default=0.10)
    ap.add_argument('--max-step', type=int, default=0, help='0 = auto')
    ap.add_argument('--gp-levels', type=int, default=2)
    ap.add_argument('--methods', nargs='+', default=['plain', 'hybrid'])
    ap.add_argument('--dark', default=None,
                    help='dark file; subtracted per-pixel from the chunk')
    ap.add_argument('--dark-skip-first', type=int, default=1,
                    help='drop N leading dark frames before averaging. Frame 0 '
                         'of both data and dark is an outlier (mean 1852 vs '
                         '1890), so the default drops it.')
    ap.add_argument('--json', default=None)
    a = ap.parse_args()

    mm, n_total = open_ge5(a.ge5, a.header, a.ny, a.nx)
    end = min(a.start + a.nframes, n_total)
    print(f'{Path(a.ge5).name}: {n_total} frames of {a.ny}x{a.nx}, '
          f'header={a.header}', flush=True)

    t0 = time.time()
    data = np.ascontiguousarray(mm[a.start:end], dtype=np.float32)

    if a.dark:
        dmm, n_dark = open_ge5(a.dark, a.header, a.ny, a.nx)
        keep = np.asarray(dmm[a.dark_skip_first:], dtype=np.float32)
        dark = keep.mean(axis=0)
        data -= dark          # per-pixel; also cancels the stuck dead/hot pixels
        print(f'dark: {Path(a.dark).name}  {n_dark} frames, averaged '
              f'{keep.shape[0]} (skipped first {a.dark_skip_first})  '
              f'mean={dark.mean():.2f} std={dark.std():.2f}', flush=True)

    dr = float(data.max() - data.min())
    print(f'chunk frames [{a.start}:{end}) shape={data.shape} '
          f'{data.nbytes / 2**20:.0f} MiB  range=[{data.min():.0f}, '
          f'{data.max():.0f}]  dr={dr:.0f}  mean={data.mean():.1f}  '
          f'read={time.time() - t0:.1f}s', flush=True)

    rows = []
    with tempfile.TemporaryDirectory() as tmpd:
        for eb_abs in a.ebs:
            eb_rel = eb_abs / dr
            print(f'\n=== eb_abs={eb_abs:g} counts  (eb_rel={eb_rel:.3e}) ===',
                  flush=True)
            for meth in a.methods:
                if meth == 'plain':
                    m = sh.run_plain(data, eb_abs, tmpd)
                else:
                    m = sh.run_hybrid(data, eb_rel, tmpd, a.anchor_frac,
                                      a.max_step, a.gp_levels)
                m.update(method=meth, eb_abs_requested=eb_abs, eb_rel=eb_rel,
                         shape=list(data.shape), kind='ge5',
                         start=a.start, nframes=int(end - a.start))
                rows.append(m)
                if 'error' in m:
                    print(f'  {meth:7s} ERROR: {m["error"]}', flush=True)
                else:
                    split = ''
                    if 'gp_time' in m:
                        split = (f'  [GP {m["gp_time"]:6.2f}s + QoZ '
                                 f'{m["qoz_time"]:5.2f}s, {m.get("backend","?")}]')
                    print(f'  {meth:7s} CR={m["cr"]:8.2f}x  PSNR={m["psnr"]:7.2f}dB  '
                          f'maxerr={m["max_err"]:9.4g}  bound_ok={m["bound_ok"]}  '
                          f'tc={m["comp_time"]:7.2f}s  td={m["decomp_time"]:6.2f}s'
                          f'{split}', flush=True)

    ok = [r for r in rows if 'error' not in r]
    print(f'\n=== {len(ok)}/{len(rows)} succeeded; bound respected in '
          f'{sum(r["bound_ok"] for r in ok)}/{len(ok)} ===')
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=2))
        print(f'wrote {a.json}')
    return 0 if ok and len(ok) == len(rows) and all(r['bound_ok'] for r in ok) else 1


if __name__ == '__main__':
    sys.exit(main())
