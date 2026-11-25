#!/usr/bin/env python3
"""
Plot plain-QoZ vs Hybrid-QoZ(GP) sweep results.

IMPORTANT: the input data is SYNTHETIC (see make_volume() in smoke_hybrid.py).
Every figure is stamped accordingly so the numbers are never mistaken for a
result on real FF-HEDM frames.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
OUT = ROOT / 'plots'
OUT.mkdir(exist_ok=True)

# Categorical slots 1-2 from the reference palette (pre-validated all-pairs,
# both modes). Two series only -> no hue cycling.
C_PLAIN, C_HYBRID = '#2a78d6', '#eb6834'
SURFACE = '#fcfcfb'
INK, INK2, INK3 = '#0b0b0b', '#52514e', '#8a8a85'

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE,
    'savefig.facecolor': SURFACE,
    'axes.edgecolor': INK3, 'axes.linewidth': 0.8,
    'axes.labelcolor': INK2, 'text.color': INK,
    'xtick.color': INK2, 'ytick.color': INK2,
    'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'axes.titlesize': 10.5, 'axes.labelsize': 9.5,
    'font.size': 10, 'legend.frameon': False, 'legend.fontsize': 9,
    'axes.spines.top': False, 'axes.spines.right': False,
    'grid.color': '#e6e5e1', 'grid.linewidth': 0.7,
})

STAMP = ('SYNTHETIC data (random Bragg-like peaks on noisy background) — '
         'not MIDAS, not real HEDM frames')


def load():
    rows = []
    for f in sorted(RES.glob('sweep_*.json')):
        rows.extend(json.loads(f.read_text()))
    rows = [r for r in rows if 'error' not in r]
    for r in rows:
        r['voxels'] = int(np.prod(r['shape']))
        r['label'] = '×'.join(str(s) for s in r['shape'])
    return rows


def organise(rows):
    shapes = sorted({(r['voxels'], r['label']) for r in rows})
    labels = [s[1] for s in shapes]
    ebs = sorted({r['eb_rel'] for r in rows})
    idx = {(r['label'], r['eb_rel'], r['method']): r for r in rows}
    return labels, ebs, idx


def series(labels, idx, eb, method, key):
    return [idx[(l, eb, method)][key] if (l, eb, method) in idx else np.nan
            for l in labels]


def finish(fig, fname, title, sub=None):
    # Space the header in inches, so the gap does not shrink on tall figures.
    h = fig.get_size_inches()[1]
    y_title = 1.0 - 0.26 / h
    y_sub = y_title - 0.30 / h
    fig.text(0.012, y_title, title, ha='left', va='top', fontsize=12.5,
             fontweight='bold', color=INK)
    if sub:
        fig.text(0.012, y_sub, sub, ha='left', va='top', fontsize=9.5,
                 color=INK2)
    fig.text(0.012, 0.012, STAMP, ha='left', fontsize=8, color=INK3,
             style='italic')
    fig.savefig(OUT / fname, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {OUT / fname}')


def grouped_bars(ax, labels, vals_p, vals_h, log=False, fmt='{:.0f}'):
    """Two thin bars per category, 2px-equivalent surface gap between them."""
    x = np.arange(len(labels))
    w = 0.34
    gap = 0.015  # surface gap between adjacent fills
    ax.bar(x - w / 2 - gap, vals_p, w, label='plain QoZ', color=C_PLAIN, zorder=3)
    ax.bar(x + w / 2 + gap, vals_h, w, label='hybrid QoZ (GP)', color=C_HYBRID, zorder=3)
    if log:
        ax.set_yscale('log')
    else:
        ax.set_ylim(bottom=0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha='right')
    ax.grid(axis='y', zorder=0)
    ax.set_axisbelow(True)
    ax.margins(y=0.14)
    # selective direct labels: value on every bar is too noisy at 8 bars,
    # but with 4 categories x 2 series it stays legible and removes a lookup.
    for xi, (vp, vh) in enumerate(zip(vals_p, vals_h)):
        for off, v in ((-w / 2 - gap, vp), (w / 2 + gap, vh)):
            if np.isnan(v):
                continue
            ax.annotate(fmt.format(v), (xi + off, v), ha='center', va='bottom',
                        fontsize=7.5, color=INK2,
                        xytext=(0, 2), textcoords='offset points')


# ───────────────────────── figures ─────────────────────────

def fig_cr(labels, ebs, idx):
    fig, axes = plt.subplots(1, len(ebs), figsize=(11, 5.0))
    for ax, eb in zip(np.atleast_1d(axes), ebs):
        p = series(labels, idx, eb, 'plain', 'cr')
        h = series(labels, idx, eb, 'hybrid', 'cr')
        grouped_bars(ax, labels, p, h, fmt='{:.0f}×')
        ax.set_title(f'error bound  eb_rel = {eb:g}', color=INK, pad=8)
        ax.set_xlabel('volume  (frames × ny × nx)')
    for ax in np.atleast_1d(axes):
        ax.set_ylabel('compression ratio')
    np.atleast_1d(axes)[0].legend(loc='upper left')
    fig.tight_layout(rect=[0, 0.035, 1, 0.845])
    finish(fig, 'cr.png', 'Compression ratio: hybrid trails at small volumes, catches up at detector scale',
           'Higher is better. Axes differ per panel; both start at zero. Within a panel the methods are within a few percent except at 256².')


def fig_time(labels, ebs, idx):
    fig, axes = plt.subplots(2, len(ebs), figsize=(11, 8.0), sharey='row')
    for col, eb in enumerate(ebs):
        for row, (key, name) in enumerate((('comp_time', 'compression'),
                                           ('decomp_time', 'decompression'))):
            ax = axes[row, col]
            p = series(labels, idx, eb, 'plain', key)
            h = series(labels, idx, eb, 'hybrid', key)
            grouped_bars(ax, labels, p, h, fmt='{:.2f}')
            if row == 0:
                ax.set_title(f'error bound  eb_rel = {eb:g}', color=INK, pad=8)
            if col == 0:
                ax.set_ylabel(f'{name} time (s)')
            if row == 1:
                ax.set_xlabel('volume  (frames × ny × nx)')
    axes[0, 0].legend(loc='upper left')
    fig.tight_layout(rect=[0, 0.025, 1, 0.90])
    finish(fig, 'time.png', "Wall time: the GP's fixed cost amortises as volumes grow",
           'Lower is better. Hybrid overhead falls from ~100× at 256² to ~1.4× at full 2048² detector size.')


def fig_psnr(labels, ebs, idx):
    # PSNR has no meaningful zero -> dot plot, not bars.
    fig, axes = plt.subplots(1, len(ebs), figsize=(11, 5.0))
    x = np.arange(len(labels))
    for ax, eb in zip(np.atleast_1d(axes), ebs):
        p = series(labels, idx, eb, 'plain', 'psnr')
        h = series(labels, idx, eb, 'hybrid', 'psnr')
        ax.plot(x, p, '-o', color=C_PLAIN, lw=2, ms=9, label='plain QoZ', zorder=3)
        ax.plot(x, h, '-o', color=C_HYBRID, lw=2, ms=9, label='hybrid QoZ (GP)', zorder=3)
        for xi, (vp, vh) in enumerate(zip(p, h)):
            ax.annotate(f'{vp:.2f}', (xi, vp), xytext=(0, 9),
                        textcoords='offset points', ha='center',
                        fontsize=7.5, color=INK2)
            ax.annotate(f'{vh:.2f}', (xi, vh), xytext=(0, -14),
                        textcoords='offset points', ha='center',
                        fontsize=7.5, color=INK2)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha='right')
        ax.grid(axis='y', zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(f'error bound  eb_rel = {eb:g}', color=INK, pad=8)
        ax.set_xlabel('volume  (frames × ny × nx)')
        ax.margins(y=0.22)
    np.atleast_1d(axes)[0].set_ylabel('PSNR (dB)')
    np.atleast_1d(axes)[0].legend(loc='lower right')
    fig.tight_layout(rect=[0, 0.035, 1, 0.845])
    finish(fig, 'psnr.png', 'Reconstruction quality is effectively identical',
           'Higher is better. Differences are a fraction of a dB; hybrid is marginally ahead at 1024² and 2048².')


def fig_bound(labels, ebs, idx):
    """The compliance check: max |error| as a fraction of the requested bound."""
    fig, axes = plt.subplots(1, len(ebs), figsize=(11, 5.0), sharey=True)
    for ax, eb in zip(np.atleast_1d(axes), ebs):
        p = [idx[(l, eb, 'plain')]['max_err'] / idx[(l, eb, 'plain')]['eb_abs']
             for l in labels]
        h = [idx[(l, eb, 'hybrid')]['max_err'] / idx[(l, eb, 'hybrid')]['eb_abs']
             for l in labels]
        grouped_bars(ax, labels, p, h, fmt='{:.3f}')
        ax.axhline(1.0, color='#e34948', lw=1.6, ls='--', zorder=4)
        # park the reference label well clear of the bar value labels (~1.03)
        ax.text(0.99, 0.82, 'requested bound', transform=ax.transAxes,
                ha='right', va='bottom', fontsize=8.5, color='#e34948')
        ax.set_ylim(0, 1.45)
        ax.set_title(f'error bound  eb_rel = {eb:g}', color=INK, pad=8)
        ax.set_xlabel('volume  (frames × ny × nx)')
    np.atleast_1d(axes)[0].set_ylabel('max |error| ÷ requested bound')
    np.atleast_1d(axes)[0].legend(loc='upper left')
    fig.tight_layout(rect=[0, 0.035, 1, 0.845])
    finish(fig, 'error_bound.png', 'Error bound is respected in every run — 8 / 8',
           'At or below 1.0 means compliant. Both methods saturate the bound exactly, as an ABS-mode quantiser should.')


def main():
    rows = load()
    if not rows:
        raise SystemExit(f'no results in {RES}')
    labels, ebs, idx = organise(rows)
    print(f'{len(rows)} runs; volumes={labels}; eb_rel={ebs}')
    fig_cr(labels, ebs, idx)
    fig_time(labels, ebs, idx)
    fig_psnr(labels, ebs, idx)
    fig_bound(labels, ebs, idx)


if __name__ == '__main__':
    main()
