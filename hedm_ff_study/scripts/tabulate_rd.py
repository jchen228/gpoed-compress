#!/usr/bin/env python3
"""
Rate-distortion table across every dataset and configuration.

Columns
-------
  rate   bits per value = cmp_bytes*8 / N.  EXACT (from stored cmp_bytes+shape).
  CR     compression ratio.                  stored.
  PSNR   dB.                                 stored.
  NRMSE  RMSE / data_range = 10^(-PSNR/20).  EXACT from PSNR, unit-free, so it
         is the one distortion number comparable ACROSS datasets.
  MSE    DERIVED as range^2 / 10^(PSNR/10); needs the data range, which older
         result files do not store. Shown only where the range is known, and
         marked accordingly. New runs record mse/rmse directly.
  maxerr stored; equals the requested bound for an ABS-mode quantiser.

Writes RATE_DISTORTION.md.
"""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'

# data ranges recorded in the run logs, needed to derive MSE for older files
RANGES = {
    'hedm_raw': 15049.0,       # raw frames, chunk 688:752
    'hedm_dark': 14722.0,      # dark-subtracted, same chunk
    'miranda_density': 2.000058,
    'miranda_slab': 1.99269,      # slices 112:144, the live mixing layer
    'isabel_U': 92.5808,          # slices 0:32
    'isabel_CLOUD': 0.00204795,   # slices 0:32
}

# file -> (dataset, configuration, range-key)
FILES = [
    ('ge5_auto.json',        'HEDM raw',  'volume64, auto, numpy (PRE-FIX)',  'hedm_raw'),
    ('ge5_ms32.json',        'HEDM raw',  'volume64, ms32, numpy (PRE-FIX)',  'hedm_raw'),
    ('fix_raw_auto.json',    'HEDM raw',  'volume64, auto, numpy',            'hedm_raw'),
    ('fix_dark_auto.json',   'HEDM dark', 'volume64, auto, numpy',            'hedm_dark'),
    ('fix_dark_ms32.json',   'HEDM dark', 'volume64, ms32, numpy',            'hedm_dark'),
    ('jax_dark_auto.json',   'HEDM dark', 'volume64, auto, jax',              'hedm_dark'),
    ('jax_dark_ms32.json',   'HEDM dark', 'volume64, ms32, jax',              'hedm_dark'),
    ('slicewise.json',       'HEDM dark', 'volume16 / slicewise',             'hedm_dark'),
    ('peakqual.json',        'HEDM dark', 'volume16, peak metrics',           'hedm_dark'),
    ('miranda_density.json', 'Miranda',   'whole volume, numpy',              'miranda_density'),
    ('slice_miranda.json',   'Miranda',   'volume32 / slicewise (slab 112:144)', 'miranda_slab'),
    ('slice_isabel_U.json',  'Isabel U',  'volume32 / slicewise',             'isabel_U'),
    ('slice_isabel_CLOUD.json', 'Isabel CLOUD', 'volume32 / slicewise',       'isabel_CLOUD'),
]


def nvals(r):
    s = r.get('shape')
    if not s:
        return None
    n = 1
    for d in s:
        n *= d
    return n


def main():
    out = ['# Rate–distortion: all datasets, all configurations\n',
           'rate = bits/value (exact). NRMSE = RMSE/range = 10^(−PSNR/20), '
           'exact from PSNR and unit-free, so it is the distortion measure '
           'comparable across datasets. MSE is derived from PSNR and the data '
           'range where known (†), and recorded directly by newer runs.\n']
    for fname, ds, cfg, rk in FILES:
        p = RES / fname
        if not p.exists():
            out.append(f'\n## {ds} — {cfg}\n\n_(not run)_\n')
            continue
        rows = [r for r in json.loads(p.read_text())
                if isinstance(r, dict) and 'error' not in r and 'psnr' in r]
        if not rows:
            out.append(f'\n## {ds} — {cfg}\n\n_(no usable rows)_\n')
            continue
        rng = RANGES.get(rk)
        out.append(f'\n## {ds} — {cfg}\n')
        has_mode = any('mode' in r for r in rows)
        hdr = '| eb | ' + ('mode | ' if has_mode else '') + \
              'method | rate (bpv) | CR | PSNR (dB) | NRMSE | MSE | max err |'
        out.append(hdr)
        out.append('|---:|' + ('---|' if has_mode else '') +
                   '---|---:|---:|---:|---:|---:|---:|')
        def k(r):
            return (r.get('eb_abs_requested', r.get('eb', r.get('eb_rel', 0))),
                    r.get('mode', ''), r.get('method', ''))
        for r in sorted(rows, key=k):
            eb = r.get('eb_abs_requested', r.get('eb', r.get('eb_rel')))
            n = nvals(r)
            rate = (r['cmp_bytes'] * 8.0 / n if n and 'cmp_bytes' in r
                    else r.get('bit_rate'))
            psnr = r['psnr']
            nrmse = 10 ** (-psnr / 20.0)
            if 'mse' in r:
                mse = f"{r['mse']:.4g}"
            elif rng:
                mse = f"{(rng ** 2) / (10 ** (psnr / 10.0)):.4g}†"
            else:
                mse = '—'
            ebs = f'{eb:g}' if eb is not None and eb >= 0.5 else (
                f'{eb:.0e}' if eb is not None else '—')
            cells = [ebs]
            if has_mode:
                cells.append(r.get('mode', '—'))
            cells += [r.get('method', '—'),
                      f'{rate:.4f}' if rate else '—',
                      f"{r['cr']:.2f}",
                      f'{psnr:.2f}',
                      f'{nrmse:.3e}',
                      mse,
                      f"{r.get('max_err', float('nan')):.4g}"]
            out.append('| ' + ' | '.join(cells) + ' |')
    txt = '\n'.join(out) + '\n'
    (ROOT / 'RATE_DISTORTION.md').write_text(txt)
    print(txt)
    print(f'wrote {ROOT / "RATE_DISTORTION.md"}')

    # ── machine-readable: one tidy row per measurement ──────────────────
    cols = ['dataset', 'configuration', 'mode', 'method', 'eb', 'eb_type',
            'rate_bpv', 'cr', 'psnr_db', 'nrmse', 'mse', 'mse_derived',
            'rmse', 'max_err', 'bound_ok', 'n_values', 'cmp_bytes',
            'data_range', 'comp_time_s', 'decomp_time_s', 'source_file']
    csv_rows = []
    for fname, ds, cfg, rk in FILES:
        p2 = RES / fname
        if not p2.exists():
            continue
        rng = RANGES.get(rk)
        for r in json.loads(p2.read_text()):
            if not isinstance(r, dict) or 'error' in r or 'psnr' not in r:
                continue
            n = nvals(r)
            psnr = r['psnr']
            nr = 10 ** (-psnr / 20.0)
            if 'mse' in r:
                mse, derived = r['mse'], False
            elif rng:
                mse, derived = (rng ** 2) / (10 ** (psnr / 10.0)), True
            else:
                mse, derived = '', ''
            eb = r.get('eb_abs_requested', r.get('eb', r.get('eb_rel')))
            ebt = 'relative' if ds.startswith(('Miranda', 'Isabel')) else 'abs_counts'
            csv_rows.append({
                'dataset': ds, 'configuration': cfg,
                'mode': r.get('mode', 'volume'), 'method': r.get('method', ''),
                'eb': eb, 'eb_type': ebt,
                'rate_bpv': (r['cmp_bytes'] * 8.0 / n) if (n and 'cmp_bytes' in r)
                            else r.get('bit_rate', ''),
                'cr': r.get('cr', ''), 'psnr_db': psnr, 'nrmse': nr,
                'mse': mse, 'mse_derived': derived,
                'rmse': r.get('rmse', (math.sqrt(mse) if isinstance(mse, float) else '')),
                'max_err': r.get('max_err', ''), 'bound_ok': r.get('bound_ok', ''),
                'n_values': n or '', 'cmp_bytes': r.get('cmp_bytes', ''),
                'data_range': r.get('data_range', rng or ''),
                'comp_time_s': r.get('comp_time', ''),
                'decomp_time_s': r.get('decomp_time', ''),
                'source_file': fname})
    outcsv = ROOT / 'rate_distortion.csv'
    with outcsv.open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader(); w.writerows(csv_rows)
    print(f'wrote {outcsv}  ({len(csv_rows)} rows)')


if __name__ == '__main__':
    main()
