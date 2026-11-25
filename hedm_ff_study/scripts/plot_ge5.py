#!/usr/bin/env python3
"""
Comparison plots for plain QoZ vs Hybrid-QoZ(GP) on REAL GE5 FF-HEDM frames.

Reads results/fix_{raw_auto,dark_auto,dark_ms32}.json produced by run_ge5.py.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / 'results', ROOT / 'plots'
OUT.mkdir(exist_ok=True)

# Categorical slots 1-3 of the reference palette (pre-validated all-pairs,
# both modes). Never cycled.
C1, C2, C3 = '#2a78d6', '#eb6834', '#1baf7a'
SURFACE, INK, INK2, INK3 = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8a85'
RED = '#e34948'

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

ARMS = [
    ('raw_auto', 'raw frames\nauto max_step'),
    ('dark_auto', 'dark-subtracted\nauto max_step'),
    ('dark_ms32', 'dark-subtracted\nmax_step = 32'),
]
STAMP = ('park_ss_ff_270MPa_000510.edf.ge5 — frames 688:752 (64 × 2048 × 2048). '
         'Real FF-HEDM data. rp_cholesky_select overflow fixed.')


def load():
    out = {}
    for tag, _ in ARMS:
        f = RES / f'fix_{tag}.json'
        if f.exists():
            rows = [r for r in json.loads(f.read_text()) if 'error' not in r]
            if rows:
                out[tag] = rows
    return out


def arm_series(rows, method, key):
    d = {r['eb_abs_requested']: r for r in rows if r['method'] == method}
    ebs = sorted(d)
    return np.array(ebs, float), np.array([d[e][key] for e in ebs], float)


# --slide: omit the baked-in title/subtitle (the slide supplies them) and
# write <name>_slide.png, so the figure is not double-titled in the deck.
SLIDE = '--slide' in sys.argv


def finish(fig, fname, title, sub=None):
    h = fig.get_size_inches()[1]
    if not SLIDE:
        fig.text(0.012, 1.0 - 0.26 / h, title, ha='left', va='top',
                 fontsize=12.5, fontweight='bold', color=INK)
        if sub:
            fig.text(0.012, 1.0 - 0.56 / h, sub, ha='left', va='top',
                     fontsize=9.5, color=INK2)
    fig.text(0.012, 0.012, STAMP, ha='left', fontsize=8, color=INK3,
             style='italic')
    if SLIDE:
        fname = fname.replace('.png', '_slide.png')
    fig.savefig(OUT / fname, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {OUT / fname}')


def fig_cr(data):
    arms = [(t, lab) for t, lab in ARMS if t in data]
    fig, axes = plt.subplots(1, len(arms), figsize=(4.0 * len(arms) + 0.6, 5.0),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (tag, lab) in zip(axes, arms):
        for meth, col, name in (('plain', C1, 'plain QoZ'),
                                ('hybrid', C2, 'hybrid QoZ (GP)')):
            x, y = arm_series(data[tag], meth, 'cr')
            ax.plot(x, y, '-o', color=col, lw=2, ms=8, label=name, zorder=3)
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xticks([0.5, 1, 2, 4, 8, 16, 32])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.grid(True, which='major', zorder=0); ax.set_axisbelow(True)
        ax.set_title(lab, color=INK, pad=8)
        ax.set_xlabel('absolute error bound (detector counts)')
    axes[0].set_ylabel('compression ratio')
    axes[0].legend(loc='upper left')
    fig.tight_layout(rect=[0, 0.035, 1, (1.0 if SLIDE else 0.845)])
    finish(fig, 'ge5_cr.png', 'Compression ratio vs error bound',
           'Higher is better. Both axes log. Note CR at a FIXED bound is not the whole story — see the rate-distortion figure.')


def fig_rd(data):
    """The honest comparison: CR against the distortion actually achieved."""
    arms = [(t, lab) for t, lab in ARMS if t in data]
    fig, axes = plt.subplots(1, len(arms), figsize=(4.0 * len(arms) + 0.6, 5.0),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (tag, lab) in zip(axes, arms):
        for meth, col, name in (('plain', C1, 'plain QoZ'),
                                ('hybrid', C2, 'hybrid QoZ (GP)')):
            _, cr = arm_series(data[tag], meth, 'cr')
            _, ps = arm_series(data[tag], meth, 'psnr')
            o = np.argsort(ps)
            ax.plot(ps[o], cr[o], '-o', color=col, lw=2, ms=8, label=name, zorder=3)
        ax.set_yscale('log')
        ax.invert_xaxis()   # better quality to the left -> cheaper to the right
        ax.grid(True, zorder=0); ax.set_axisbelow(True)
        ax.set_title(lab, color=INK, pad=8)
        ax.set_xlabel('PSNR (dB)  —  higher quality to the left')
    axes[0].set_ylabel('compression ratio')
    axes[0].legend(loc='upper left')
    fig.tight_layout(rect=[0, 0.035, 1, (1.0 if SLIDE else 0.845)])
    finish(fig, 'ge5_rate_distortion.png',
           'Rate–distortion: the like-for-like comparison',
           'Up and to the right is better. A curve that sits above the other delivers more compression at the same reconstruction quality.')


def fig_delta(data):
    """Percent CR advantage of hybrid over plain, per arm."""
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    arms_here = [(t, l) for t, l in ARMS if t in data]
    for si, ((tag, lab), col) in enumerate(zip(arms_here, (C1, C2, C3))):
        x, cp = arm_series(data[tag], 'plain', 'cr')
        _, ch = arm_series(data[tag], 'hybrid', 'cr')
        d = 100.0 * (ch - cp) / cp
        ax.plot(x, d, '-o', color=col, lw=2, ms=8,
                label=lab.replace('\n', ', '), zorder=3)
        # stagger labels per series so overlapping points stay legible
        dy = 9 if si % 2 == 0 else -15
        for xi, di in zip(x, d):
            ax.annotate(f'{di:+.0f}%', (xi, di), xytext=(0, dy),
                        textcoords='offset points', ha='center',
                        fontsize=7.5, color=col)
    ax.axhline(0, color=RED, lw=1.6, ls='--', zorder=4)
    # no caption on the zero line: the subtitle already explains it, and any
    # label here collides with the value labels at the extreme bounds.
    ax.set_xscale('log')
    ax.set_xticks([0.5, 1, 2, 4, 8, 16, 32])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.grid(True, zorder=0); ax.set_axisbelow(True)
    ax.set_xlabel('absolute error bound (detector counts)')
    ax.set_ylabel('hybrid CR advantage over plain (%)')
    ax.legend(loc='best')
    fig.tight_layout(rect=[0, 0.035, 1, (1.0 if SLIDE else 0.85)])
    finish(fig, 'ge5_delta.png', 'Does the GP hybrid actually beat plain QoZ?',
           'Above the dashed line the hybrid compresses better. Read alongside the rate-distortion figure: a CR gain with lower PSNR is a trade, not a win.')


def fig_time(data):
    arms = [(t, lab) for t, lab in ARMS if t in data]
    fig, axes = plt.subplots(2, len(arms),
                             figsize=(4.0 * len(arms) + 0.6, 8.0), sharey='row')
    axes = np.atleast_2d(axes)
    if axes.shape[0] == 1:
        axes = axes.T
    for col_i, (tag, lab) in enumerate(arms):
        for row, (key, nm) in enumerate((('comp_time', 'compression'),
                                         ('decomp_time', 'decompression'))):
            ax = axes[row, col_i]
            for meth, col, name in (('plain', C1, 'plain QoZ'),
                                    ('hybrid', C2, 'hybrid QoZ (GP)')):
                x, y = arm_series(data[tag], meth, key)
                ax.plot(x, y, '-o', color=col, lw=2, ms=8, label=name, zorder=3)
            ax.set_xscale('log'); ax.set_ylim(bottom=0)
            ax.set_xticks([0.5, 1, 2, 4, 8, 16, 32])
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.grid(True, zorder=0); ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(lab, color=INK, pad=8)
            else:
                ax.set_xlabel('absolute error bound (detector counts)')
            if col_i == 0:
                ax.set_ylabel(f'{nm} time (s)')
    axes[0, 0].legend(loc='best')
    fig.tight_layout(rect=[0, 0.025, 1, (1.0 if SLIDE else 0.90)])
    finish(fig, 'ge5_time.png', 'Wall time per 1 GiB chunk',
           'Lower is better. The hybrid pays a GP overhead on top of QoZ; max_step=32 makes that overhead dominate.')


def main():
    data = load()
    if not data:
        raise SystemExit(f'no fix_*.json results in {RES}')
    print('arms found:', ', '.join(data))
    fig_cr(data); fig_rd(data); fig_delta(data); fig_time(data)


if __name__ == '__main__':
    main()
