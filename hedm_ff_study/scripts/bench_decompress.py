#!/usr/bin/env python3
"""
Dedicated decompression benchmark.

Compression is paid once; decompression is paid every time anyone reads the
data. This compresses a chunk ONCE per (method, bound) and then times
decompression repeatedly, reporting min / median / spread, throughput, and
the phase breakdown for the hybrid.

Reports throughput two ways:
  * output MiB/s  -- how fast reconstructed volume is produced (what a
                     consumer of the data experiences)
  * compressed MiB/s -- how fast the stored bytes are consumed (what a
                     network or archive sees)
"""
import argparse
import json
import statistics as st
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import smoke_hybrid as sh  # pins BLAS threads before numpy

import numpy as np
from run_ge5 import open_ge5


def bench_plain(data, eb_abs, tmpd, reps):
    """Time only the QoZ decompress call, after compressing once."""
    import subprocess
    f_in, f_cmp, f_dec = (Path(tmpd) / n for n in ('b.f32', 'b.qoz', 'b.out'))
    data.tofile(f_in)
    rdims = [str(d) for d in reversed(data.shape)]
    dflag = f'-{data.ndim}'
    r = subprocess.run([str(sh.QOZ_PLAIN), '-f', '-i', str(f_in), '-z', str(f_cmp),
                        '-M', 'ABS', str(eb_abs), '-q', '4', dflag, *rdims],
                       capture_output=True)
    if r.returncode != 0:
        return {'error': r.stderr.decode(errors='replace')[:300]}
    cmp_bytes = f_cmp.stat().st_size

    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        r = subprocess.run([str(sh.QOZ_PLAIN), '-f', '-z', str(f_cmp),
                            '-o', str(f_dec), '-M', 'ABS', str(eb_abs),
                            '-q', '4', dflag, *rdims], capture_output=True)
        dec = np.fromfile(f_dec, dtype=np.float32)
        ts.append(time.perf_counter() - t0)
        if r.returncode != 0:
            return {'error': r.stderr.decode(errors='replace')[:300]}
    return dict(times=ts, cmp_bytes=cmp_bytes)


def bench_hybrid(data, eb_rel, tmpd, reps, anchor_frac, max_step, gp_levels):
    from hybrid_qoz_gp import HybridQoZGP
    h = HybridQoZGP(qoz_bin=str(sh.QOZ_HYBRID), anchor_frac=anchor_frac,
                    max_step=max_step, gp_levels=gp_levels)
    out = Path(tmpd) / 'b.hyb'
    info = h.compress(data, eb_rel, str(out), tmp_dir=tmpd)
    if 'error' in info:
        return {'error': info['error']}

    ts, phases = [], []
    for _ in range(reps):
        _, t = h.decompress(str(out), data.shape, eb_rel, tmp_dir=tmpd)
        ts.append(t)
        ph = getattr(h, 'last_decompress_timing', None)
        if ph:
            phases.append(ph)
    agg = {}
    if phases:
        for k in ('header', 'l0', 'levels', 'qoz'):
            agg[k] = st.median(p[k] for p in phases)
    return dict(times=ts, cmp_bytes=out.stat().st_size, phases=agg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ge5')
    ap.add_argument('--dark', default=None)
    ap.add_argument('--dark-skip-first', type=int, default=1)
    ap.add_argument('--header', type=int, default=8192)
    ap.add_argument('--ny', type=int, default=2048)
    ap.add_argument('--nx', type=int, default=2048)
    ap.add_argument('--start', type=int, default=688)
    ap.add_argument('--nframes', type=int, default=64)
    ap.add_argument('--ebs', nargs='+', type=float,
                    default=[0.5, 1, 2, 4, 8, 16, 32])
    ap.add_argument('--reps', type=int, default=5)
    ap.add_argument('--anchor-frac', type=float, default=0.10)
    ap.add_argument('--max-step', type=int, default=0)
    ap.add_argument('--gp-levels', type=int, default=2)
    ap.add_argument('--json', default=None)
    a = ap.parse_args()

    mm, n_total = open_ge5(a.ge5, a.header, a.ny, a.nx)
    data = np.ascontiguousarray(mm[a.start:a.start + a.nframes], dtype=np.float32)
    if a.dark:
        dmm, _ = open_ge5(a.dark, a.header, a.ny, a.nx)
        data -= np.asarray(dmm[a.dark_skip_first:], dtype=np.float32).mean(axis=0)
    dr = float(data.max() - data.min())
    out_mib = data.nbytes / 2 ** 20
    print(f'chunk [{a.start}:{a.start+a.nframes}]  {out_mib:.0f} MiB output  '
          f'dr={dr:.0f}  reps={a.reps}\n', flush=True)

    print(f"{'eb':>5} {'method':>7} | {'min':>7} {'median':>7} {'max':>7} "
          f"{'spread':>7} | {'out MiB/s':>10} {'cmp MiB/s':>10} | "
          f"{'l0':>6} {'lvl':>6} {'qoz':>7}")
    rows = []
    with tempfile.TemporaryDirectory() as tmpd:
        for eb in a.ebs:
            for meth in ('plain', 'hybrid'):
                if meth == 'plain':
                    r = bench_plain(data, eb, tmpd, a.reps)
                else:
                    r = bench_hybrid(data, eb / dr, tmpd, a.reps,
                                     a.anchor_frac, a.max_step, a.gp_levels)
                if 'error' in r:
                    print(f'{eb:>5g} {meth:>7} | ERROR {r["error"][:60]}')
                    continue
                ts = r['times']
                lo, md, hi = min(ts), st.median(ts), max(ts)
                cmib = r['cmp_bytes'] / 2 ** 20
                ph = r.get('phases', {})
                pstr = (f"{ph.get('l0',0):>6.2f} {ph.get('levels',0):>6.2f} "
                        f"{ph.get('qoz',0):>7.2f}") if ph else f"{'':>6} {'':>6} {'':>7}"
                print(f'{eb:>5g} {meth:>7} | {lo:>6.2f}s {md:>6.2f}s {hi:>6.2f}s '
                      f'{100*(hi-lo)/md:>6.1f}% | {out_mib/md:>10.1f} '
                      f'{cmib/md:>10.2f} | {pstr}', flush=True)
                rows.append(dict(eb=eb, method=meth, times=ts, min=lo,
                                 median=md, max=hi, out_mib=out_mib,
                                 cmp_mib=cmib, phases=ph))

    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=2))
        print(f'\nwrote {a.json}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
