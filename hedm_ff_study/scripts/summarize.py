#!/usr/bin/env python3
"""Aggregate smoke_hybrid.py JSON results into a comparison table."""
import json
import sys
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / 'results'


def main():
    rows = []
    for f in sorted(RES.glob('sweep_*.json')):
        rows.extend(json.loads(f.read_text()))
    if not rows:
        sys.exit(f'no results in {RES}')

    # group by (shape, eb_rel) so plain and hybrid sit side by side
    keyed = {}
    for r in rows:
        keyed.setdefault(('x'.join(map(str, r['shape'])), r['eb_rel']), {})[r['method']] = r

    hdr = (f"{'shape':>14} {'eb_rel':>7} | {'CR plain':>9} {'CR hyb':>9} {'CR Δ%':>7} | "
           f"{'PSNR pl':>8} {'PSNR hy':>8} | {'tc plain':>9} {'tc hyb':>9} {'slowdown':>9} | bound")
    print(hdr)
    print('-' * len(hdr))

    n_ok = n_bad = 0
    for (shape, eb), m in sorted(keyed.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        p, h = m.get('plain'), m.get('hybrid')
        if not p or not h or 'error' in p or 'error' in h:
            err = (p or h or {}).get('error', 'missing arm')
            print(f'{shape:>14} {eb:>7.0e} | ERROR: {str(err)[:70]}')
            n_bad += 1
            continue
        d_cr = 100.0 * (h['cr'] - p['cr']) / p['cr']
        slow = h['comp_time'] / max(p['comp_time'], 1e-9)
        ok = p['bound_ok'] and h['bound_ok']
        n_ok += ok
        n_bad += (not ok)
        print(f"{shape:>14} {eb:>7.0e} | {p['cr']:>9.2f} {h['cr']:>9.2f} {d_cr:>+7.1f} | "
              f"{p['psnr']:>8.2f} {h['psnr']:>8.2f} | {p['comp_time']:>9.2f} "
              f"{h['comp_time']:>9.2f} {slow:>8.0f}x | {'ok' if ok else 'VIOLATED'}")

    print(f"\n{n_ok} comparisons with bound respected, {n_bad} problem rows")

    # hybrid-specific detail: where do its bytes go?
    print(f"\n{'shape':>14} {'eb_rel':>7} | {'n_coarse':>8} {'anchors':>8} {'maxStep':>7} | "
          f"{'hdr KB':>8} {'qoz KB':>9} {'hdr %':>6}")
    for (shape, eb), m in sorted(keyed.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        h = m.get('hybrid')
        if not h or 'error' in h or 'n_coarse' not in h:
            continue
        hk, qk = h['header_bytes'] / 1024, h['qoz_bytes'] / 1024
        print(f"{shape:>14} {eb:>7.0e} | {h['n_coarse']:>8} {h['n_anchors']:>8} "
              f"{h['max_step']:>7} | {hk:>8.1f} {qk:>9.1f} {100*hk/(hk+qk):>5.1f}%")


if __name__ == '__main__':
    main()
