#!/usr/bin/env python3
"""
Slicewise (2-D, per-frame) vs volume (3-D, whole chunk) compression.

Slicewise gives per-frame random access -- MIDAS can decompress one omega
frame without touching the rest -- at the cost of discarding inter-frame
correlation and paying one QoZ subprocess spawn per frame instead of per
chunk.

Metrics are computed over the WHOLE stack in both modes so they are directly
comparable:
  CR      = total original bytes / total compressed bytes
  PSNR    = over the full reconstructed stack
  max err = worst single voxel anywhere in the stack

NOTE: the hybrid's level-1 GP refinement is disabled in 2-D
(get_level1_grid returns empty for non-3D input), so the slicewise hybrid runs
level-0 only. Its numbers here are a floor, not the method's ceiling.
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'share'))
import smoke_hybrid as sh

import numpy as np
import ge5io


def metrics(orig, dec, eb_abs, cmp_bytes):
    err = np.abs(orig.astype(np.float64) - dec.astype(np.float64))
    mx = float(err.max())
    rng = float(orig.max() - orig.min())
    mse = float((err ** 2).mean())
    psnr = float('inf') if mse == 0 else 20 * np.log10(rng) - 10 * np.log10(mse)
    return dict(cr=orig.nbytes / cmp_bytes, psnr=psnr, max_err=mx,
                bound_ok=bool(mx <= eb_abs * (1 + 1e-5) + 1e-6),
                cmp_bytes=int(cmp_bytes))


def run_volume(data, eb_abs, eb_rel, meth, tmpd, af, ms, gl):
    t0 = time.perf_counter()
    m = (sh.run_plain(data, eb_abs, tmpd) if meth == 'plain'
         else sh.run_hybrid(data, eb_rel, tmpd, af, ms, gl))
    m['wall'] = time.perf_counter() - t0
    m['n_calls'] = 1
    return m


def run_slicewise(data, eb_abs, meth, tmpd, af, ms, gl):
    """Compress each frame independently; aggregate over the whole stack."""
    nf = data.shape[0]
    tot_cmp = 0
    tc = td = 0.0
    dec = np.empty_like(data)
    t0 = time.perf_counter()
    n_const = n_degenerate = 0
    for i in range(nf):
        fr = np.ascontiguousarray(data[i])
        dr = float(fr.max() - fr.min())

        # A CONSTANT slice carries one number. Feeding it to the GP is both
        # wasteful and unsafe: fitting hyperparameters to N identical values
        # collapses v_std, the normalisation degenerates and NaN propagates
        # into the reconstruction. (Isabel CLOUD slice 0 is 100 % zeros and
        # did exactly this -- one bad slice turned the whole stack's metrics
        # into NaN.) Store the constant and move on.
        if dr <= 0:
            n_const += 1
            dec[i] = fr
            tot_cmp += 4                      # one float32
            continue

        # Sparsity gate, mirroring the upstream harness (SPARSE_THRESH=0.5):
        # if most of the field sits at the minimum there is nothing for the GP
        # to model, and the fit is ill-conditioned. Fall back to plain.
        use = meth
        if meth == 'hybrid':
            near_min = float((fr <= fr.min() + 1e-12 * max(dr, 1e-30)).mean())
            if near_min > 0.50:
                use = 'plain'
                n_degenerate += 1

        if use == 'plain':
            m = sh.run_plain(fr, eb_abs, tmpd)
        else:
            m = sh.run_hybrid(fr, eb_abs / dr, tmpd, af, ms, gl)
        if 'error' in m:
            return {'error': f'frame {i}: {m["error"]}'}
        tot_cmp += m['cmp_bytes']
        tc += m['comp_time']; td += m['decomp_time']
        # reconstruct this frame for stack-level metrics
        d_i = _redo(fr, eb_abs, dr, use, tmpd, af, ms, gl)
        # Catch a poisoned slice HERE, naming it, rather than letting one NaN
        # silently turn every aggregate metric into NaN.
        if not np.isfinite(d_i).all():
            return {'error': f'frame {i}: reconstruction has '
                             f'{int((~np.isfinite(d_i)).sum())} non-finite '
                             f'voxels (dr={dr:.4g})'}
        dec[i] = d_i
    wall = time.perf_counter() - t0
    out = metrics(data, dec, eb_abs, tot_cmp)
    out.update(comp_time=tc, decomp_time=td, wall=wall, n_calls=nf,
               n_constant_slices=n_const, n_sparse_fallback=n_degenerate)
    return out


def _redo(fr, eb_abs, dr, meth, tmpd, af, ms, gl):
    """Re-run just to recover the decompressed frame (run_* return metrics)."""
    import subprocess
    if meth == 'plain':
        f_in, f_cmp, f_dec = (Path(tmpd) / n for n in ('s.f32', 's.qoz', 's.out'))
        fr.tofile(f_in)
        rd = [str(d) for d in reversed(fr.shape)]
        df = f'-{fr.ndim}'
        subprocess.run([str(sh.QOZ_PLAIN), '-f', '-i', str(f_in), '-z', str(f_cmp),
                        '-M', 'ABS', str(eb_abs), '-q', '4', df, *rd],
                       capture_output=True)
        subprocess.run([str(sh.QOZ_PLAIN), '-f', '-z', str(f_cmp), '-o', str(f_dec),
                        '-M', 'ABS', str(eb_abs), '-q', '4', df, *rd],
                       capture_output=True)
        return np.fromfile(f_dec, dtype=np.float32).reshape(fr.shape)
    from hybrid_qoz_gp import HybridQoZGP
    h = HybridQoZGP(qoz_bin=str(sh.QOZ_HYBRID), anchor_frac=af,
                    max_step=ms, gp_levels=gl)
    out = Path(tmpd) / 's.hyb'
    h.compress(fr, eb_abs / dr, str(out), tmp_dir=tmpd)
    d, _ = h.decompress(str(out), fr.shape, eb_abs / dr, tmp_dir=tmpd)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ge5', nargs='?', default=None,
                    help='GE5 file (omit when using --raw)')
    ap.add_argument('--raw', default=None,
                    help='plain binary volume (Miranda .d64, Isabel .f32)')
    ap.add_argument('--dims', nargs=3, type=int, default=None,
                    help='z y x for --raw')
    ap.add_argument('--dtype', default='f32', choices=['f32', 'f64'],
                    help='dtype of --raw; f64 is cast to f32')
    ap.add_argument('--label', default=None, help='name for the output rows')
    ap.add_argument('--dark', default=None)
    ap.add_argument('--start', type=int, default=688)
    ap.add_argument('--nframes', type=int, default=16)
    ap.add_argument('--ebs', nargs='+', type=float,
                    default=[0.5, 1, 2, 4, 8, 16, 32])
    ap.add_argument('--eb-mode', default='abs', choices=['abs', 'rel'],
                    help='abs = detector counts (HEDM); rel = fraction of the '
                         'data range (Miranda/Isabel convention)')
    ap.add_argument('--anchor-frac', type=float, default=0.10)
    ap.add_argument('--max-step', type=int, default=0)
    ap.add_argument('--gp-levels', type=int, default=2)
    ap.add_argument('--modes', nargs='+', default=['volume', 'slicewise'])
    ap.add_argument('--json', default=None)
    a = ap.parse_args()

    if a.raw:
        dt = np.float32 if a.dtype == 'f32' else np.float64
        vol = np.fromfile(a.raw, dtype=dt).reshape(a.dims)
        nf = min(a.nframes, vol.shape[0]) if a.nframes else vol.shape[0]
        data = np.ascontiguousarray(vol[a.start:a.start + nf], dtype=np.float32)
        label = a.label or Path(a.raw).stem
    else:
        mm, n = ge5io.open_ge5(a.ge5)
        data = np.ascontiguousarray(mm[a.start:a.start + a.nframes],
                                    dtype=np.float32)
        if a.dark:
            data -= ge5io.read_dark(a.dark)
        label = a.label or 'hedm'
    dr = float(data.max() - data.min())
    print(f'{label}: slices [{a.start}:{a.start+data.shape[0]}] {data.shape} '
          f'{data.nbytes/2**20:.0f} MiB  dr={dr:.6g}\n', flush=True)

    print(f"{'eb':>5} {'mode':>10} {'method':>7} | {'CR':>9} {'PSNR':>7} "
          f"{'maxerr':>8} {'bnd':>4} | {'wall':>8} {'tc':>8} {'td':>7} "
          f"{'calls':>6} {'s/call':>7}")
    rows = []
    with tempfile.TemporaryDirectory() as tmpd:
        for eb in a.ebs:
            eb = eb if a.eb_mode == 'abs' else eb * dr
            for mode in a.modes:
                for meth in ('plain', 'hybrid'):
                    if mode == 'volume':
                        m = run_volume(data, eb, eb / dr, meth, tmpd,
                                       a.anchor_frac, a.max_step, a.gp_levels)
                    else:
                        m = run_slicewise(data, eb, meth, tmpd, a.anchor_frac,
                                          a.max_step, a.gp_levels)
                    if 'error' in m:
                        print(f'{eb:>5g} {mode:>10} {meth:>7} | ERROR '
                              f'{str(m["error"])[:60]}', flush=True)
                        continue
                    m.update(eb_abs_requested=eb, mode=mode, method=meth,
                             nframes=data.shape[0], dataset=label)
                    rows.append(m)
                    print(f'{eb:>5g} {mode:>10} {meth:>7} | {m["cr"]:>9.2f} '
                          f'{m["psnr"]:>7.2f} {m["max_err"]:>8.3g} '
                          f'{str(m["bound_ok"])[:4]:>4} | {m["wall"]:>7.2f}s '
                          f'{m["comp_time"]:>7.2f}s {m["decomp_time"]:>6.2f}s '
                          f'{m["n_calls"]:>6} {m["wall"]/m["n_calls"]:>6.3f}s',
                          flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=2))
        print(f'\nwrote {a.json}')
    ok = [r for r in rows if r.get('bound_ok')]
    print(f'bound respected {len(ok)}/{len(rows)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
