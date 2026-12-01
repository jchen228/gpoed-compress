#!/usr/bin/env python3
"""
Publication figures for ICS 2027 (ACM sigconf, two-column).

Conventions enforced here:
  * Vector PDF output. No rasterised plots in a paper.
  * TrueType font embedding (pdf.fonttype=42) -- ACM rejects Type 3.
  * Sized to the sigconf text block: 3.33 in single column, 7.0 in full width.
  * Figure text at 7-8 pt, so it is legible at print size without zooming.
  * NO titles inside figures -- the LaTeX caption is the title. Axis labels
    and legends carry everything else.
  * Colourblind-safe palette, validated; plain and hybrid keep the SAME colour
    in every figure so the reader learns it once.

Usage:  python pubfig.py            # writes paper_figs/*.pdf (+ .png previews)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
OUT = ROOT / 'paper_figs'
OUT.mkdir(exist_ok=True)

# ── ACM sigconf geometry ──────────────────────────────────────────────────
COL = 3.33          # single-column width, inches
FULL = 7.00         # full text width, inches

# ── palette: fixed roles, never reassigned between figures ────────────────
C_PLAIN = '#2a78d6'     # blue
C_HYB = '#eb6834'       # orange
C_THIRD = '#1baf7a'     # aqua (third series where needed)
C_REF = '#e34948'       # red, reference lines only
INK, INK2, INK3 = '#0b0b0b', '#3d3d3d', '#8a8a85'

plt.rcParams.update({
    'pdf.fonttype': 42, 'ps.fonttype': 42,      # ACM: embed TrueType
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'savefig.facecolor': 'white', 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.01,
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'axes.linewidth': 0.6, 'axes.edgecolor': '#444444',
    'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK2, 'ytick.color': INK2,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'lines.linewidth': 1.2, 'lines.markersize': 3.5,
    'legend.frameon': False, 'legend.handlelength': 1.6,
    'legend.labelspacing': 0.25, 'legend.borderaxespad': 0.3,
    'axes.spines.top': False, 'axes.spines.right': False,
    'grid.color': '#dddddd', 'grid.linewidth': 0.5,
    'axes.grid': True, 'axes.axisbelow': True,
})

EBS = [0.5, 1, 2, 4, 8, 16, 32]

# "1" not "1.0" on the error-bound axis
_EBFMT = matplotlib.ticker.FuncFormatter(
    lambda v, _: f'{v:g}')


def eb_axis(ax):
    ax.set_xscale('log')
    ax.set_xticks(EBS)
    ax.set_xticks([], minor=True)
    ax.xaxis.set_major_formatter(_EBFMT)


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=400 if ext == 'png' else None)
    plt.close(fig)
    print(f'  {name}.pdf')


def load(f):
    p = RES / f
    return json.loads(p.read_text()) if p.exists() else None


def by(rows, **kw):
    out = [r for r in rows if all(r.get(k) == v for k, v in kw.items())
           and 'error' not in r]
    return sorted(out, key=lambda r: r.get('eb_abs_requested', r.get('eb', 0)))


def ebkey(r):
    return r.get('eb_abs_requested', r.get('eb'))


# ── Fig 1: rate-distortion, the headline comparison ───────────────────────
def fig_rd():
    rows = load('jax_dark_auto.json')
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    for meth, c, lab in (('plain', C_PLAIN, 'QoZ'),
                         ('hybrid', C_HYB, 'Hybrid-QoZ (GP)')):
        s = by(rows, method=meth)
        ax.plot([r['psnr'] for r in s], [r['cr'] for r in s],
                '-o', color=c, label=lab, clip_on=False)
    ax.set_yscale('log')
    ax.invert_xaxis()
    ax.set_xlabel('PSNR (dB)')
    ax.set_ylabel(r'compression ratio')
    ax.legend(loc='upper left')
    save(fig, 'fig1_rate_distortion')


# ── Fig 2: every compression mode we ran, CR vs error bound ───────────────
def fig_modes():
    sl = load('slicewise.json')
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.4), sharey=True)
    for ax, mode, ttl in ((a1, 'volume', 'volume (3-D chunk)'),
                          (a2, 'slicewise', 'slicewise (2-D frames)')):
        for meth, c, lab in (('plain', C_PLAIN, 'QoZ'),
                             ('hybrid', C_HYB, 'Hybrid-QoZ (GP)')):
            s = by(sl, mode=mode, method=meth)
            ax.plot([ebkey(r) for r in s], [r['cr'] for r in s],
                    '-o', color=c, label=lab, clip_on=False)
        ax.set_yscale('log')
        eb_axis(ax)
        ax.set_xlabel('absolute error bound (detector counts)')
        ax.text(0.04, 0.93, ttl, transform=ax.transAxes, va='top',
                fontsize=7.5, color=INK2)
    a1.set_ylabel('compression ratio')
    a1.legend(loc='upper left', bbox_to_anchor=(0.0, 0.86))
    fig.tight_layout(pad=0.3)
    save(fig, 'fig2_modes')


# ── Fig 3: what the omega axis is worth ───────────────────────────────────
def fig_omega_value():
    sl = load('slicewise.json')
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    for meth, c, lab in (('plain', C_PLAIN, 'QoZ'),
                         ('hybrid', C_HYB, 'Hybrid-QoZ (GP)')):
        v = {ebkey(r): r['cr'] for r in by(sl, mode='volume', method=meth)}
        s = {ebkey(r): r['cr'] for r in by(sl, mode='slicewise', method=meth)}
        ks = [k for k in EBS if k in v and k in s]
        ax.plot(ks, [v[k] / s[k] for k in ks], '-o', color=c, label=lab,
                clip_on=False)
    ax.axhline(1.0, color=C_REF, lw=0.8, ls='--', zorder=1)
    eb_axis(ax)
    ax.set_xlabel('absolute error bound (detector counts)')
    ax.set_ylabel(r'CR$_{\mathrm{volume}}$ / CR$_{\mathrm{slicewise}}$')
    ax.legend(loc='upper left')
    save(fig, 'fig3_omega_value')


# ── Fig 4: Pareto, CR vs bandwidth ────────────────────────────────────────
def fig_pareto():
    comp, dec = load('jax_dark_auto.json'), load('benchdec_auto.json')
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.4), sharey=True)
    for meth, c, lab in (('plain', C_PLAIN, 'QoZ'),
                         ('hybrid', C_HYB, 'Hybrid-QoZ (GP)')):
        s = by(comp, method=meth)
        a1.plot([1024.0 / r['comp_time'] for r in s], [r['cr'] for r in s],
                '-o', color=c, label=lab, clip_on=False)
        d = sorted([r for r in dec if r['method'] == meth], key=lambda r: r['eb'])
        a2.plot([r['out_mib'] / r['median'] for r in d],
                [r['out_mib'] / r['cmp_mib'] for r in d],
                '-o', color=c, label=lab, clip_on=False)
    for ax, xl, ttl in ((a1, 'compression throughput (MiB/s)', 'compression'),
                        (a2, 'decompression throughput (MiB/s)', 'decompression')):
        ax.set_yscale('log'); ax.set_xlabel(xl)
        ax.text(0.04, 0.93, ttl, transform=ax.transAxes, va='top',
                fontsize=7.5, color=INK2)
    a1.set_ylabel('compression ratio')
    a1.legend(loc='lower right')
    fig.tight_layout(pad=0.3)
    save(fig, 'fig4_pareto')


# ── Fig 5: concurrency scaling ────────────────────────────────────────────
def fig_scaling():
    w, wall = [1, 2, 4], [273.6, 123.2, 72.0]
    sp = [wall[0] / x for x in wall]
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    ax.plot(w, w, '--', color=C_REF, lw=0.8, label='ideal')
    ax.plot(w, sp, '-o', color=C_HYB, label='measured', clip_on=False)
    for x, y in zip(w, sp):
        ax.annotate(f'{y:.2f}$\\times$', (x, y), xytext=(3, -7),
                    textcoords='offset points', fontsize=6.5, color=INK2)
    ax.set_xticks(w)
    ax.set_xlabel('concurrent chunk workers')
    ax.set_ylabel('speedup')
    ax.legend(loc='upper left')
    save(fig, 'fig5_scaling')


# ── Fig 6: second dataset (Miranda) ───────────────────────────────────────
def fig_miranda():
    rows = load('miranda_density.json')
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    for meth, c, lab in (('plain', C_PLAIN, 'QoZ'),
                         ('hybrid', C_HYB, 'Hybrid-QoZ (GP)')):
        s = sorted([r for r in rows if r['method'] == meth],
                   key=lambda r: r['eb_rel'])
        ax.plot([r['psnr'] for r in s], [r['cr'] for r in s],
                '-o', color=c, label=lab, clip_on=False)
    ax.set_yscale('log'); ax.invert_xaxis()
    ax.set_xlabel('PSNR (dB)')
    ax.set_ylabel('compression ratio')
    ax.legend(loc='upper left')
    save(fig, 'fig6_miranda')


if __name__ == '__main__':
    print(f'writing to {OUT}/')
    for f in (fig_rd, fig_modes, fig_omega_value, fig_pareto, fig_scaling,
              fig_miranda):
        try:
            f()
        except Exception as e:                               # noqa: BLE001
            print(f'  SKIP {f.__name__}: {type(e).__name__}: {e}')
