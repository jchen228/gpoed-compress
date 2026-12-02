#!/usr/bin/env python3
"""
Peak-restricted quality sweep: does the science-carrying signal survive?

For each error bound and method, compress -> decompress -> compare ONLY the
peak regions (above MIDAS `RingThresh`), because whole-volume PSNR is
dominated by the 99.9 % of voxels that are empty background.
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'share'))
import smoke_hybrid as sh

import numpy as np
import ge5io
from peak_metrics import peak_metrics, format_row


def decomp_plain(data, eb, tmpd):
    f_in, f_cmp, f_dec = (Path(tmpd) / n for n in ('q.f32', 'q.qoz', 'q.out'))
    data.tofile(f_in)
    rd = [str(d) for d in reversed(data.shape)]
    df = f'-{data.ndim}'
    for cmd in (
        [str(sh.QOZ_PLAIN), '-f', '-i', str(f_in), '-z', str(f_cmp),
         '-M', 'ABS', str(eb), '-q', '4', df, *rd],
        [str(sh.QOZ_PLAIN), '-f', '-z', str(f_cmp), '-o', str(f_dec),
         '-M', 'ABS', str(eb), '-q', '4', df, *rd]):
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.decode(errors='replace')[:200])
    return np.fromfile(f_dec, dtype=np.float32).reshape(data.shape), \
        f_cmp.stat().st_size


def decomp_hybrid(data, eb, dr, tmpd, af, ms, gl):
    from hybrid_qoz_gp import HybridQoZGP
    h = HybridQoZGP(qoz_bin=str(sh.QOZ_HYBRID), anchor_frac=af,
                    max_step=ms, gp_levels=gl)
    out = Path(tmpd) / 'h.bin'
    info = h.compress(data, eb / dr, str(out), tmp_dir=tmpd)
    if 'error' in info:
        raise RuntimeError(info['error'])
    dec, _ = h.decompress(str(out), data.shape, eb / dr, tmp_dir=tmpd)
    return dec, out.stat().st_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ge5')
    ap.add_argument('--dark', required=True)
    ap.add_argument('--start', type=int, default=688)
    ap.add_argument('--nframes', type=int, default=16)
    ap.add_argument('--ebs', nargs='+', type=float,
                    default=[0.5, 1, 2, 4, 8, 16, 32])
    ap.add_argument('--ring-thresh', type=float, default=10.0,
                    help='MIDAS RingThresh; Example/Parameters.txt uses 10')
    ap.add_argument('--min-voxels', type=int, default=2)
    ap.add_argument('--anchor-frac', type=float, default=0.10)
    ap.add_argument('--max-step', type=int, default=0)
    ap.add_argument('--gp-levels', type=int, default=2)
    ap.add_argument('--json', default=None)
    a = ap.parse_args()

    dark = ge5io.read_dark(a.dark)
    mm, _ = ge5io.open_ge5(a.ge5)
    data = np.ascontiguousarray(mm[a.start:a.start + a.nframes],
                                dtype=np.float32) - dark
    dr = float(data.max() - data.min())
    base = peak_metrics(data, data, a.ring_thresh, a.min_voxels)
    print(f'chunk [{a.start}:{a.start+a.nframes}] {data.shape}  dr={dr:.0f}  '
          f'RingThresh={a.ring_thresh:g}')
    print(f'  {base["n_peaks_orig"]} peaks, '
          f'{base["n_voxels_above_orig"]:,} voxels above threshold '
          f'({100*base["frac_above_thresh"]:.4f} % of volume)\n', flush=True)

    rows = []
    with tempfile.TemporaryDirectory() as tmpd:
        for eb in a.ebs:
            for meth in ('plain', 'hybrid'):
                t0 = time.time()
                try:
                    if meth == 'plain':
                        dec, nb = decomp_plain(data, eb, tmpd)
                    else:
                        dec, nb = decomp_hybrid(data, eb, dr, tmpd,
                                                a.anchor_frac, a.max_step,
                                                a.gp_levels)
                except Exception as e:                        # noqa: BLE001
                    print(f'  eb={eb:<5g} {meth:7s} ERROR {str(e)[:70]}',
                          flush=True)
                    continue
                m = peak_metrics(data, dec, a.ring_thresh, a.min_voxels)
                m.update(eb=eb, method=meth, cr=data.nbytes / nb,
                         wall=time.time() - t0)
                rows.append(m)
                print(f'  eb={eb:<5g} {meth:7s} CR={m["cr"]:8.1f}  '
                      + format_row(m), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=2))
        print(f'\nwrote {a.json}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
