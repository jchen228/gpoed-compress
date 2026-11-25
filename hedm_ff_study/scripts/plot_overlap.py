#!/usr/bin/env python3
"""Concurrency-overlap scaling and decompression phase breakdown."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'plots'
OUT.mkdir(exist_ok=True)

C1, C2, C3 = '#2a78d6', '#eb6834', '#1baf7a'
SURFACE, INK, INK2, INK3 = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8a85'
RED = '#e34948'

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE,
    'savefig.facecolor': SURFACE, 'axes.edgecolor': INK3,
    'axes.linewidth': 0.8, 'axes.labelcolor': INK2, 'text.color': INK,
    'xtick.color': INK2, 'ytick.color': INK2, 'xtick.labelsize': 9,
    'ytick.labelsize': 9, 'axes.titlesize': 10.5, 'axes.labelsize': 9.5,
    'font.size': 10, 'legend.frameon': False, 'legend.fontsize': 9,
    'axes.spines.top': False, 'axes.spines.right': False,
    'grid.color': '#e6e5e1', 'grid.linewidth': 0.7,
})

WORKERS = [1, 2, 4]
WALL = [273.6, 123.2, 72.0]
STAMP = ('park_ss_ff_270MPa_000510 — 6 chunks × 1 GiB, eb = 8 counts, '
         'jax backend, 1×H200. Same frames in every arm.')

SLIDE = '--slide' in __import__('sys').argv


def finish(fig, name, title, sub):
    h = fig.get_size_inches()[1]
    if not SLIDE:
        fig.text(0.012, 1 - 0.26 / h, title, ha='left', va='top',
                 fontsize=12.5, fontweight='bold', color=INK)
        fig.text(0.012, 1 - 0.56 / h, sub, ha='left', va='top',
                 fontsize=9.5, color=INK2)
    fig.text(0.012, 0.012, STAMP, ha='left', fontsize=8, color=INK3,
             style='italic')
    f = name.replace('.png', '_slide.png') if SLIDE else name
    fig.savefig(OUT / f, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {OUT / f}')


def fig_scaling():
    sp = [WALL[0] / w for w in WALL]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.6))

    x = np.arange(len(WORKERS))
    ax1.bar(x, WALL, 0.5, color=C1, zorder=3)
    for xi, v in zip(x, WALL):
        ax1.annotate(f'{v:.0f}s', (xi, v), xytext=(0, 3),
                     textcoords='offset points', ha='center',
                     fontsize=9, color=INK2)
    ax1.set_xticks(x); ax1.set_xticklabels(WORKERS)
    ax1.set_ylim(bottom=0); ax1.margins(y=0.16)
    ax1.set_xlabel('concurrent chunk workers'); ax1.set_ylabel('wall time (s)')
    ax1.set_title('Wall time for 6 chunks', color=INK, pad=8)
    ax1.grid(axis='y', zorder=0); ax1.set_axisbelow(True)

    ax2.plot(WORKERS, WORKERS, '--', color=RED, lw=1.6, zorder=2,
             label='ideal (linear)')
    ax2.plot(WORKERS, sp, '-o', color=C2, lw=2, ms=9, zorder=3,
             label='measured')
    for wk, s in zip(WORKERS, sp):
        ax2.annotate(f'{s:.2f}×', (wk, s), xytext=(6, -10),
                     textcoords='offset points', fontsize=9, color=C2)
    ax2.set_xticks(WORKERS); ax2.set_xlabel('concurrent chunk workers')
    ax2.set_ylabel('speedup vs 1 worker')
    ax2.set_title('Scaling: 95 % efficiency at 4 workers', color=INK, pad=8)
    ax2.grid(zorder=0); ax2.set_axisbelow(True); ax2.legend(loc='upper left')

    fig.tight_layout(rect=[0, 0.035, 1, 1.0 if SLIDE else 0.845])
    finish(fig, 'overlap_scaling.png',
           'Overlapping GP (GPU) with QoZ (CPU subprocess)',
           'The GP and the QoZ subprocess use disjoint resources, so chunks '
           'pipeline almost perfectly. 17.1 min → 4.5 min for a full scan.')


def fig_decomp_phases():
    f = ROOT / 'results' / 'benchdec_auto.json'
    if not f.exists():
        print('benchdec_auto.json not present — skipping phase figure')
        return
    rows = [r for r in json.loads(f.read_text()) if r['method'] == 'hybrid'
            and r.get('phases')]
    if not rows:
        print('no hybrid phase data — skipping')
        return
    ebs = [r['eb'] for r in rows]
    keys = ('l0', 'levels', 'qoz')
    labels = ('l0 assembly', 'level-1 GP', 'QoZ + file I/O')
    cols = (C3, C2, C1)

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    x = np.arange(len(ebs))
    bottom = np.zeros(len(ebs))
    for k, lab, c in zip(keys, labels, cols):
        v = np.array([r['phases'].get(k, 0.0) for r in rows])
        ax.bar(x, v, 0.55, bottom=bottom, label=lab, color=c, zorder=3,
               edgecolor=SURFACE, linewidth=1.5)
        bottom += v
    for xi, tot in zip(x, bottom):
        ax.annotate(f'{tot:.1f}s', (xi, tot), xytext=(0, 3),
                    textcoords='offset points', ha='center', fontsize=8.5,
                    color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{e:g}' for e in ebs])
    ax.set_xlabel('absolute error bound (detector counts)')
    ax.set_ylabel('decompression time (s)')
    ax.set_ylim(bottom=0); ax.margins(y=0.14)
    ax.grid(axis='y', zorder=0); ax.set_axisbelow(True)
    ax.legend(loc='upper right')
    fig.tight_layout(rect=[0, 0.035, 1, 1.0 if SLIDE else 0.845])
    finish(fig, 'decomp_phases.png',
           'Decompression is dominated by the QoZ subprocess round-trip',
           'Median of 5 repeats. The GP work (l0 + level-1) is a small '
           'minority at every error bound.')


if __name__ == '__main__':
    fig_scaling()
    fig_decomp_phases()
