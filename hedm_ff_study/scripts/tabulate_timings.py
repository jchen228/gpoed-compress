#!/usr/bin/env python3
"""
Total-timing tables across every run in this session.

Writes TIMINGS.md and prints the same tables.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'

RUNS = [
    ('fix_raw_auto.json',    'HEDM raw',  'auto',        'numpy', 1024, ''),
    ('fix_dark_auto.json',   'HEDM dark', 'auto',        'numpy', 1024, ''),
    ('fix_dark_ms32.json',   'HEDM dark', 'max_step=32', 'numpy', 1024, ''),
    ('jax_dark_auto.json',   'HEDM dark', 'auto',        'jax',   1024, ''),
    ('jax_dark_ms32.json',   'HEDM dark', 'max_step=32', 'jax',   1024, 'contended'),
    ('ge5_auto.json',        'HEDM raw',  'auto',        'numpy (pre-fix)', 1024, ''),
    ('ge5_ms32.json',        'HEDM raw',  'max_step=32', 'numpy (pre-fix)', 1024, ''),
    ('miranda_density.json', 'Miranda',   'auto',        'numpy', 151,  ''),
]


def load(f):
    p = RES / f
    if not p.exists():
        return None
    r = [x for x in json.loads(p.read_text()) if 'error' not in x]
    return r or None


def main():
    out = []
    w = out.append
    w('# Total timings\n')
    w('All runs on kkt, 8 CPU cores, `OMP_NUM_THREADS=1`, 1×H200 where JAX is '
      'used. HEDM = 64×2048×2048 chunk (1024 MiB); Miranda = 256×384×384 '
      '(151 MiB). Each run sweeps 7 error bounds (Miranda 5).\n')

    # ── 1. totals per arm ───────────────────────────────────────────────────
    w('\n## 1. Total time per sweep (all bounds summed)\n')
    w('| dataset | arm | backend | runs | plain C | plain D | plain **total** '
      '| hybrid C | hybrid D | hybrid **total** | overhead |')
    w('|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    rows_cache = {}
    for f, ds, arm, be, mib, note in RUNS:
        rows = load(f)
        if not rows:
            continue
        rows_cache[f] = (rows, ds, arm, be, mib, note)
        agg = {}
        for m in ('plain', 'hybrid'):
            sel = [r for r in rows if r['method'] == m]
            agg[m] = (sum(r['comp_time'] for r in sel),
                      sum(r['decomp_time'] for r in sel), len(sel))
        pc, pd, npl = agg['plain']
        hc, hd, nhy = agg['hybrid']
        ov = (hc + hd) / (pc + pd) if pc + pd else float('nan')
        lbl = f'{be}' + (f' *({note})*' if note else '')
        w(f'| {ds} | {arm} | {lbl} | {npl} | {pc:.1f}s | {pd:.1f}s | '
          f'**{pc+pd:.1f}s** | {hc:.1f}s | {hd:.1f}s | **{hc+hd:.1f}s** | '
          f'{ov:.1f}× |')

    # ── 2. per-GiB normalised ───────────────────────────────────────────────
    w('\n## 2. Normalised: seconds per GiB (median over bounds)\n')
    w('| dataset | arm | backend | plain C | plain D | hybrid C | hybrid D |')
    w('|---|---|---|---:|---:|---:|---:|')
    import statistics as st
    for f, (rows, ds, arm, be, mib, note) in rows_cache.items():
        g = mib / 1024.0
        v = {}
        for m in ('plain', 'hybrid'):
            sel = [r for r in rows if r['method'] == m]
            v[m] = (st.median(r['comp_time'] for r in sel) / g,
                    st.median(r['decomp_time'] for r in sel) / g)
        lbl = f'{be}' + (f' *({note})*' if note else '')
        w(f'| {ds} | {arm} | {lbl} | {v["plain"][0]:.2f} | {v["plain"][1]:.2f} '
          f'| {v["hybrid"][0]:.2f} | {v["hybrid"][1]:.2f} |')

    # ── 3. per-bound totals (compress + decompress) ─────────────────────────
    w('\n## 3. Total time per run (compress + decompress), by error bound\n')
    w('HEDM bounds in detector counts; Miranda relative.\n')
    hdr_runs = [(f, c) for f, c in rows_cache.items()]
    w('| run | ' + ' | '.join(
        f'{"eb=" + (f"{e:g}" if e >= 0.5 else f"{e:.0e}")}'
        for e in (0.5, 1, 2, 4, 8, 16, 32)) + ' |')
    w('|---|' + '---:|' * 7)
    for f, (rows, ds, arm, be, mib, note) in hdr_runs:
        if ds == 'Miranda':
            continue
        idx = {}
        for r in rows:
            idx.setdefault(r['eb_abs_requested'], {})[r['method']] = r
        cells = []
        for eb in (0.5, 1, 2, 4, 8, 16, 32):
            d = idx.get(eb)
            if not d or 'hybrid' not in d:
                cells.append('—'); continue
            h = d['hybrid']
            cells.append(f"{h['comp_time'] + h['decomp_time']:.0f}s")
        lbl = f'{ds} {arm} `{be}`' + (' *(contended)*' if note else '')
        w(f'| {lbl} | ' + ' | '.join(cells) + ' |')
    w('\n*(hybrid only; plain is 11–16 s total at every HEDM bound)*')

    # ── 4. chunk scaling totals ─────────────────────────────────────────────
    chunks = sorted(RES.glob('chunk_*.json'),
                    key=lambda p: int(p.stem.split('_')[1]))
    if chunks:
        w('\n## 4. Chunk-size scaling — total time (eb = 1 count)\n')
        w('| frames | MiB | plain total | hybrid total | overhead | '
          'hybrid s/GiB | n_coarse |')
        w('|---:|---:|---:|---:|---:|---:|---:|')
        for c in chunks:
            rr = [r for r in json.loads(c.read_text())
                  if 'error' not in r and r.get('eb_abs_requested') == 1]
            p = next((r for r in rr if r['method'] == 'plain'), None)
            h = next((r for r in rr if r['method'] == 'hybrid'), None)
            if not p or not h:
                continue
            nf = h['nframes']; mib = nf * 2048 * 2048 * 4 / 2 ** 20
            pt = p['comp_time'] + p['decomp_time']
            ht = h['comp_time'] + h['decomp_time']
            w(f'| {nf} | {mib:.0f} | {pt:.1f}s | {ht:.1f}s | {ht/pt:.1f}× | '
              f'{ht/(mib/1024):.1f} | {h["n_coarse"]} |')

    # ── 5. full-scan projection ─────────────────────────────────────────────
    w('\n## 5. Full-scan projection (1441 frames = 22.5 chunks of 64)\n')
    w('| configuration | per chunk | **full scan** |')
    w('|---|---:|---:|')
    for f, (rows, ds, arm, be, mib, note) in rows_cache.items():
        if ds != 'HEDM dark':
            continue
        sel = [r for r in rows if r['method'] == 'hybrid']
        med = st.median(r['comp_time'] + r['decomp_time'] for r in sel)
        tot = med * 1441 / 64
        lbl = f'hybrid, {arm}, `{be}`' + (' *(contended)*' if note else '')
        w(f'| {lbl} | {med:.1f}s | **{tot/60:.1f} min** |')
    pl = load('fix_dark_auto.json')
    selp = [r for r in pl if r['method'] == 'plain']
    medp = st.median(r['comp_time'] + r['decomp_time'] for r in selp)
    w(f'| plain QoZ (reference) | {medp:.1f}s | **{medp*1441/64/60:.1f} min** |')

    w('\n**Caveat:** `jax max_step=32` wall times are inflated by a concurrent '
      'profiling job from eb=4 onward and should not be quoted; a clean re-run '
      'is pending. CR and PSNR are unaffected.\n')

    txt = '\n'.join(out) + '\n'
    (ROOT / 'TIMINGS.md').write_text(txt)
    print(txt)
    print(f'wrote {ROOT / "TIMINGS.md"}')


if __name__ == '__main__':
    main()
