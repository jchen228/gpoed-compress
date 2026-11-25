#!/usr/bin/env python3
"""
Consolidate every result measured in this session into one document.

Writes ALL_RESULTS.md and prints the same tables to stdout.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'

# (file, dataset, arm, backend, note)
RUNS = [
    ('ge5_auto.json',        'HEDM raw',   'auto',        'numpy', 'PRE-FIX (rp_cholesky overflow)'),
    ('ge5_ms32.json',        'HEDM raw',   'max_step=32', 'numpy', 'PRE-FIX (rp_cholesky overflow)'),
    ('fix_raw_auto.json',    'HEDM raw',   'auto',        'numpy', ''),
    ('fix_dark_auto.json',   'HEDM dark',  'auto',        'numpy', ''),
    ('fix_dark_ms32.json',   'HEDM dark',  'max_step=32', 'numpy', ''),
    ('jax_dark_auto.json',   'HEDM dark',  'auto',        'jax',   ''),
    ('jax_dark_ms32.json',   'HEDM dark',  'max_step=32', 'jax',   'timings contended from eb=4'),
    ('miranda_density.json', 'Miranda',    'auto',        'numpy', 'relative bounds'),
]


def load(f):
    p = RES / f
    if not p.exists():
        return None
    rows = [r for r in json.loads(p.read_text()) if 'error' not in r]
    return rows or None


def ebkey(r):
    # Miranda is swept on RELATIVE bounds; HEDM on absolute detector counts.
    if r.get('kind') == 'miranda':
        return r['eb_rel']
    return r.get('eb_abs_requested', r.get('eb_rel'))


def fmt_eb(eb):
    return f'{eb:g}' if eb >= 0.5 else f'{eb:.0e}'


def verdict(dcr, dps):
    if abs(dcr) <= 0.5:
        return 'parity'
    if dcr > 0 and dps > 0.005:
        return '**win both**'
    if dcr > 0:
        return 'trade'
    return 'loses'


def main():
    out = []
    w = out.append
    w('# All results — Hybrid-QoZ (GP) vs plain QoZ\n')
    w('Measured on kkt. Data: `park_ss_ff_270MPa_000510.edf.ge5`, frames '
      '688:752 (64 × 2048 × 2048, 1 GiB) unless noted; dark = '
      '`park_ss_ff_270MPa_000510.edf.dark` (10 frames, 1–9 averaged). '
      'Miranda = SDRBench `density`, 256 × 384 × 384, float64→float32.\n')
    w('`eb` is an absolute bound in detector counts for HEDM, relative for '
      'Miranda. Δ columns are hybrid minus plain.\n')

    # ── per-run detail tables ───────────────────────────────────────────────
    for f, ds, arm, backend, note in RUNS:
        rows = load(f)
        if not rows:
            w(f'\n## {ds} — {arm} — {backend}\n\n_(no results)_\n')
            continue
        idx = {(ebkey(r), r['method']): r for r in rows}
        ebs = sorted({ebkey(r) for r in rows})
        hdr = f'\n## {ds} — {arm} — backend `{backend}`'
        if note:
            hdr += f'  \n**{note}**'
        w(hdr + '\n')
        w('| eb | CR plain | CR hybrid | ΔCR | PSNR plain | PSNR hybrid | ΔPSNR | '
          'tc plain | tc hybrid | bound | verdict |')
        w('|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--:|:--|')
        nok = 0
        for eb in ebs:
            p, h = idx.get((eb, 'plain')), idx.get((eb, 'hybrid'))
            if not p or not h:
                continue
            dcr = 100 * (h['cr'] - p['cr']) / p['cr']
            dps = h['psnr'] - p['psnr']
            ok = p['bound_ok'] and h['bound_ok']
            nok += ok
            w(f"| {fmt_eb(eb)} | {p['cr']:.2f} | {h['cr']:.2f} | {dcr:+.1f}% | "
              f"{p['psnr']:.2f} | {h['psnr']:.2f} | {dps:+.2f} | "
              f"{p['comp_time']:.1f}s | {h['comp_time']:.1f}s | "
              f"{'ok' if ok else 'FAIL'} | {verdict(dcr, dps)} |")
        w(f'\nBound respected: **{nok}/{len(ebs)}**')
        hy = [r for r in rows if r['method'] == 'hybrid']
        if hy:
            w(f'  ·  n_coarse **{hy[0].get("n_coarse", "?")}**, '
              f'anchors **{hy[0].get("n_anchors", "?")}**, '
              f'max_step **{hy[0].get("max_step", "?")}**\n')

    # ── chunk-size scaling ──────────────────────────────────────────────────
    chunks = sorted(RES.glob('chunk_*.json'),
                    key=lambda p: int(p.stem.split('_')[1]))
    if chunks:
        w('\n## Chunk-size scaling (HEDM dark, auto max_step, eb = 1 count)\n')
        w('| frames | MiB | tc plain | tc hybrid | overhead | n_coarse |')
        w('|---:|---:|---:|---:|---:|---:|')
        for c in chunks:
            rows = [r for r in json.loads(c.read_text())
                    if 'error' not in r and r.get('eb_abs_requested') == 1]
            p = next((r for r in rows if r['method'] == 'plain'), None)
            h = next((r for r in rows if r['method'] == 'hybrid'), None)
            if not p or not h:
                continue
            nf = h['nframes']
            w(f"| {nf} | {nf*2048*2048*4/2**20:.0f} | {p['comp_time']:.2f}s | "
              f"{h['comp_time']:.2f}s | {h['comp_time']/p['comp_time']:.1f}× | "
              f"{h['n_coarse']} |")
        w('\n`_effective_max_step` is non-monotonic: 16–96 frames → 256 coarse '
          'points, **128 frames → 2048**, 160–256 → 512.\n')

    # ── GP acceleration ─────────────────────────────────────────────────────
    w('\n## GP acceleration (n_coarse = 8192, max_step = 32)\n')
    w('| stage | numpy | jax | speedup |')
    w('|---|---:|---:|---:|')
    w('| hyperparameter fit | 337.4 s | **5.15 s** | **65×** |')
    w('| objective calls | 1145 | 140 | 8.2× fewer |')
    w('| per objective call | 294.6 ms | 23.6 ms | 12.5× |')
    w('| rp_cholesky_select | 1.26 s | 1.26 s | (numpy) |')
    w('| predict L0 (7,373) | 0.32 s | 0.32 s | (numpy) |')
    w('| predict L1 (57,344) | 2.47 s | 2.47 s | (numpy) |')
    w('\nMeasured GP total ≈ **9.2 s**, but end-to-end reports GP ≈ 45 s — the '
      '~35 s difference is full-volume array handling inside `compress`, not GP '
      'mathematics. **Not yet directly measured.**\n')
    w('Per-NLL-evaluation micro-benchmark (H200, float64):\n')
    w('| n | CPU | GPU | speedup |')
    w('|---:|---:|---:|---:|')
    for n, c, g in ((144, 1.36, 0.44), (256, 4.98, 0.46), (512, 27.9, 0.57),
                    (1024, 79.2, 0.80), (2000, 371.5, 1.72)):
        w(f'| {n} | {c:.2f} ms | {g:.2f} ms | {c/g:.1f}× |')

    # ── defects ─────────────────────────────────────────────────────────────
    w('\n## Defects found and fixed\n')
    w('| # | Defect | Effect | Status |')
    w('|---|---|---|---|')
    w('| 1 | `Config.hpp` missing `<cstdint>`/`<array>` | build fails on GCC ≥ 13, '
      '573 cascading errors | fixed, pushed to `fix/gcc13-cstdint-includes` |')
    w('| 2 | no BLAS thread pinning in the GP | 192 threads on 512×512: '
      '**>780 s vs 19.6 s** | fixed (`QOZ_NUM_THREADS`) |')
    w('| 3 | `rp_cholesky_select` subtracts `dot(gp,gp)` twice | float64 overflow; '
      'anchor choice **worse than random** | fixed, 4 regression tests |')
    w('| 4 | JAX kernel used wrong coord convention (mine) | fitted a different '
      'kernel; HPs off 60% | fixed before merge |')

    w('\n## Caveats\n')
    w('- One chunk, one layer, one sample. No error bars.\n'
      '- Gains confined to 4–32 counts; at 0.5–2 counts (plausible peak-finding '
      'regime) hybrid and plain are indistinguishable.\n'
      '- **No MIDAS validation** — grain recovery untested. The study\'s actual '
      'question is still open.\n'
      '- `jax_dark_ms32` wall times from eb=4 onward are inflated by a '
      'concurrent profiling job; CR/PSNR unaffected.\n'
      '- numpy vs jax are **not bit-equivalent** at `max_step=32` (CR differs up '
      'to 4.2%); the backend must be pinned between compress and decompress.\n')

    txt = '\n'.join(out) + '\n'
    (ROOT / 'ALL_RESULTS.md').write_text(txt)
    print(txt)
    print(f'wrote {ROOT / "ALL_RESULTS.md"}')


if __name__ == '__main__':
    main()
