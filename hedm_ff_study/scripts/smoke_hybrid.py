#!/usr/bin/env python3
"""
Smoke test + timing harness: plain QoZ vs Hybrid-QoZ (GP) on synthetic volumes.

No dataset required. Validates that:
  1. The --l0-precomputed round trip works at all (hybrid compress -> decompress).
  2. The error bound is actually respected by both methods.
  3. Compression ratio / PSNR / wall time are comparable between methods.

Usage:
  python smoke_hybrid.py --shape 64 128 128 --kind hedm --ebs 1e-3 1e-2
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# ── BLAS thread pinning — MUST happen before numpy is imported ──────────────
# The GP works on small matrices (n_coarse is O(10^2-10^4)). On a many-core
# node (kkt has 192) OpenBLAS defaults to one thread per core, and the
# synchronisation barriers for a 512x512 Cholesky dwarf the arithmetic:
# measured 19.6s single-threaded vs >780s (unfinished) with 192 threads.
# Override with QOZ_NUM_THREADS if you ever want to experiment.
_NTHREADS = os.environ.get('QOZ_NUM_THREADS', '1')
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, _NTHREADS)

import numpy as np

REPO = Path(__file__).resolve().parents[1] / 'src' / 'gpoed-compress'
QOZ_PLAIN = REPO / 'QoZ' / 'build' / 'test' / 'qoz'
QOZ_HYBRID = REPO / 'QoZ-hybrid' / 'build' / 'test' / 'qoz'
sys.path.insert(0, str(REPO / 'hybrid_qoz_experiment'))


# ───────────────────────── synthetic volumes ─────────────────────────

def make_volume(shape, kind, seed=0):
    """shape is (nframes, ny, nx) to mirror the GE5 (nFrames, 2048, 2048) layout."""
    rng = np.random.default_rng(seed)
    nz, ny, nx = shape
    z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing='ij')

    if kind == 'smooth':
        # GP-friendly: low-frequency field. Best case for the hybrid.
        v = (np.sin(2 * np.pi * x / nx * 3) * np.cos(2 * np.pi * y / ny * 2)
             + 0.5 * np.sin(2 * np.pi * z / max(nz - 1, 1) * 1.5))
        v = v + 0.01 * rng.standard_normal(shape)
        return (1000 * (v - v.min())).astype(np.float32)

    if kind == 'hedm':
        # Realistic FF-HEDM: sparse Bragg peaks on a low noisy background.
        # This is the hard case for a GP -- the field is NOT smooth.
        bg = 80.0 + 12.0 * rng.standard_normal(shape)
        vol = np.clip(bg, 0, None)
        npeaks = max(40, (nz * ny * nx) // 40000)
        # Peaks lie near rings, as in a real detector image.
        cy, cx = ny / 2.0, nx / 2.0
        for _ in range(npeaks):
            r = rng.uniform(0.15, 0.48) * min(ny, nx)
            th = rng.uniform(0, 2 * np.pi)
            py, px = cy + r * np.sin(th), cx + r * np.cos(th)
            pz = rng.uniform(0, nz)
            amp = rng.uniform(300, 12000)
            sy = rng.uniform(1.2, 3.0)
            sz = rng.uniform(0.8, 2.0)
            zl, zh = int(max(0, pz - 4 * sz)), int(min(nz, pz + 4 * sz + 1))
            yl, yh = int(max(0, py - 4 * sy)), int(min(ny, py + 4 * sy + 1))
            xl, xh = int(max(0, px - 4 * sy)), int(min(nx, px + 4 * sy + 1))
            if zl >= zh or yl >= yh or xl >= xh:
                continue
            zz, yy, xx = np.meshgrid(np.arange(zl, zh), np.arange(yl, yh),
                                     np.arange(xl, xh), indexing='ij')
            vol[zl:zh, yl:yh, xl:xh] += amp * np.exp(
                -(((yy - py) ** 2 + (xx - px) ** 2) / (2 * sy ** 2)
                  + ((zz - pz) ** 2) / (2 * sz ** 2)))
        return np.clip(vol, 0, 65535).astype(np.float32)

    raise ValueError(kind)


# ───────────────────────── metrics ─────────────────────────

def metrics(orig, dec, eb_abs, cmp_bytes):
    err = np.abs(orig.astype(np.float64) - dec.astype(np.float64))
    maxerr = float(err.max())
    rng = float(orig.max() - orig.min())
    mse = float((err ** 2).mean())
    psnr = float('inf') if mse == 0 else 20 * np.log10(rng) - 10 * np.log10(mse)
    n = orig.size
    return dict(
        cr=orig.nbytes / cmp_bytes,
        # rate in bits per value -- the standard x-axis for rate-distortion.
        # Input is float32, so rate = 32 / CR.
        bit_rate=cmp_bytes * 8.0 / n,
        psnr=psnr,
        mse=mse,
        rmse=float(np.sqrt(mse)),
        # normalised RMSE: RMSE / data_range, i.e. 10^(-PSNR/20). Comparable
        # across datasets whose units and ranges differ.
        nrmse=float(np.sqrt(mse) / rng) if rng > 0 else float('nan'),
        data_range=rng,
        max_err=maxerr,
        eb_abs=eb_abs,
        # tiny slack for float32 round-off in the round trip
        bound_ok=bool(maxerr <= eb_abs * (1 + 1e-5) + 1e-6),
        cmp_bytes=int(cmp_bytes),
    )


# ───────────────────────── plain QoZ ─────────────────────────

def run_plain(data, eb_abs, tmpd):
    """QoZ dim convention: -3 nx ny nz, i.e. numpy shape reversed."""
    f_in, f_cmp, f_dec = (Path(tmpd) / n for n in ('p.f32', 'p.qoz', 'p.out'))
    data.tofile(f_in)
    # QoZ wants -N with N = rank, fastest-varying dim first. Hardcoding -3
    # silently breaks 2-D (slicewise) input: QoZ gets one dim too few.
    rdims = [str(d) for d in reversed(data.shape)]
    dflag = f'-{data.ndim}'

    t0 = time.time()
    r = subprocess.run([str(QOZ_PLAIN), '-f', '-i', str(f_in), '-z', str(f_cmp),
                        '-M', 'ABS', str(eb_abs), '-q', '4', dflag, *rdims],
                       capture_output=True)
    t_c = time.time() - t0
    if r.returncode != 0:
        return {'error': r.stderr.decode(errors='replace')[:400]}

    t0 = time.time()
    r = subprocess.run([str(QOZ_PLAIN), '-f', '-z', str(f_cmp), '-o', str(f_dec),
                        '-M', 'ABS', str(eb_abs), '-q', '4', dflag, *rdims],
                       capture_output=True)
    t_d = time.time() - t0
    if r.returncode != 0:
        return {'error': r.stderr.decode(errors='replace')[:400]}

    dec = np.fromfile(f_dec, dtype=np.float32).reshape(data.shape)
    m = metrics(data, dec, eb_abs, f_cmp.stat().st_size)
    m.update(comp_time=t_c, decomp_time=t_d)
    return m


# ───────────────────────── hybrid ─────────────────────────

def run_hybrid(data, eb_rel, tmpd, anchor_frac, max_step, gp_levels):
    from hybrid_qoz_gp import HybridQoZGP
    h = HybridQoZGP(qoz_bin=str(QOZ_HYBRID), anchor_frac=anchor_frac,
                    max_step=max_step, gp_levels=gp_levels)
    out = Path(tmpd) / 'h.bin'

    t0 = time.time()
    info = h.compress(data, eb_rel, str(out), tmp_dir=tmpd)
    t_c = time.time() - t0
    if 'error' in info:
        return {'error': info['error']}

    dec, t_d = h.decompress(str(out), data.shape, eb_rel, tmp_dir=tmpd)

    m = metrics(data, dec, info['eb_abs'], out.stat().st_size)
    m.update(comp_time=t_c, decomp_time=t_d,
             n_coarse=info['n_coarse'], n_anchors=info['n_anchors'],
             max_step=info['max_step'],
             header_bytes=info['header_bytes'], qoz_bytes=info['qoz_bytes'])
    # GP/QoZ split and backend, when the compressor reports them
    for k in ('gp_time', 'qoz_time', 'backend'):
        if k in info:
            m[k] = info[k]
    # decompression phase breakdown
    dt = getattr(h, 'last_decompress_timing', None)
    if dt:
        m.update({f'd_{k}': v for k, v in dt.items() if k != 'total'})
    return m


# ───────────────────────── main ─────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shape', nargs=3, type=int, default=[32, 128, 128],
                    help='nframes ny nx')
    ap.add_argument('--kind', default='hedm', choices=['hedm', 'smooth'])
    ap.add_argument('--ebs', nargs='+', type=float, default=[1e-3, 1e-2])
    ap.add_argument('--anchor-frac', type=float, default=0.10)
    ap.add_argument('--max-step', type=int, default=0, help='0 = auto')
    ap.add_argument('--gp-levels', type=int, default=2)
    ap.add_argument('--methods', nargs='+', default=['plain', 'hybrid'])
    ap.add_argument('--json', default=None)
    a = ap.parse_args()

    for b in (QOZ_PLAIN, QOZ_HYBRID):
        if not b.exists():
            sys.exit(f'missing binary: {b}')

    shape = tuple(a.shape)
    t0 = time.time()
    data = make_volume(shape, a.kind)
    print(f'volume {a.kind} {shape}  {data.nbytes/2**20:.1f} MiB  '
          f'range=[{data.min():.1f}, {data.max():.1f}]  gen={time.time()-t0:.1f}s',
          flush=True)

    dr = float(data.max() - data.min())
    rows = []
    with tempfile.TemporaryDirectory() as tmpd:
        for eb_rel in a.ebs:
            eb_abs = eb_rel * dr
            print(f'\n=== eb_rel={eb_rel:g}  (eb_abs={eb_abs:.4g} counts) ===', flush=True)
            for meth in a.methods:
                t0 = time.time()
                if meth == 'plain':
                    m = run_plain(data, eb_abs, tmpd)
                else:
                    m = run_hybrid(data, eb_rel, tmpd, a.anchor_frac,
                                   a.max_step, a.gp_levels)
                m.update(method=meth, eb_rel=eb_rel, shape=list(shape),
                         kind=a.kind, wall=time.time() - t0)
                rows.append(m)
                if 'error' in m:
                    print(f'  {meth:7s} ERROR: {m["error"]}', flush=True)
                else:
                    print(f'  {meth:7s} CR={m["cr"]:8.2f}x  PSNR={m["psnr"]:7.2f}dB  '
                          f'maxerr={m["max_err"]:10.4g}  bound_ok={m["bound_ok"]}  '
                          f'tc={m["comp_time"]:6.2f}s  td={m["decomp_time"]:6.2f}s',
                          flush=True)

    ok = [r for r in rows if 'error' not in r]
    print('\n=== summary ===')
    print(f'{len(ok)}/{len(rows)} runs succeeded; '
          f'bound respected in {sum(r["bound_ok"] for r in ok)}/{len(ok)}')
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=2))
        print(f'wrote {a.json}')
    # non-zero exit if anything failed or violated its bound
    return 0 if ok and len(ok) == len(rows) and all(r['bound_ok'] for r in ok) else 1


if __name__ == '__main__':
    sys.exit(main())
