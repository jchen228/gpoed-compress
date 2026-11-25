#!/usr/bin/env python3
"""
Robert's Pareto: compression ratio vs bandwidth.

CR alone is the wrong axis for a streaming/archival decision -- what matters is
ratio achieved per unit time. Up and to the right is better.

Two bandwidth definitions, which differ by orders of magnitude here because CR
spans 10-3000x:
  * output MiB/s     -- reconstructed volume produced per second (consumer view)
  * compressed MiB/s -- stored bytes moved per second (network / archive view)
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

C1, C2 = '#2a78d6', '#eb6834'
SURFACE, INK, INK2, INK3 = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8a85'
SLIDE = '--slide' in sys.argv
CHUNK_MIB = 1024.0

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
STAMP = ('park_ss_ff_270MPa_000510, dark-subtracted, frames 688:752 '
         '(1 GiB). Compression: auto max_step, jax. Decompression: median of 5.')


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


def main():
    comp = json.loads((RES / 'jax_dark_auto.json').read_text())
    comp = [r for r in comp if 'error' not in r]
    dec = json.loads((RES / 'benchdec_auto.json').read_text())

    fig, (axc, axd) = plt.subplots(1, 2, figsize=(11, 5.0))

    # ── (a) compression bandwidth ──────────────────────────────────────────
    for meth, col, name in (('plain', C1, 'plain QoZ'),
                            ('hybrid', C2, 'hybrid QoZ (GP)')):
        sel = sorted([r for r in comp if r['method'] == meth],
                     key=lambda r: r['eb_abs_requested'])
        bw = [CHUNK_MIB / r['comp_time'] for r in sel]
        cr = [r['cr'] for r in sel]
        axc.plot(bw, cr, '-o', color=col, lw=2, ms=8, label=name, zorder=3)
        for r, b, c in zip(sel, bw, cr):
            axc.annotate(f"{r['eb_abs_requested']:g}", (b, c), xytext=(5, -3),
                         textcoords='offset points', fontsize=7.5, color=col)
    axc.set_yscale('log')
    axc.set_xlabel('compression bandwidth (output MiB/s)')
    axc.set_ylabel('compression ratio')
    axc.set_title('Compression', color=INK, pad=8)
    axc.grid(zorder=0); axc.set_axisbelow(True); axc.legend(loc='upper left')

    # ── (b) decompression bandwidth ────────────────────────────────────────
    for meth, col, name in (('plain', C1, 'plain QoZ'),
                            ('hybrid', C2, 'hybrid QoZ (GP)')):
        sel = sorted([r for r in dec if r['method'] == meth], key=lambda r: r['eb'])
        bw = [r['out_mib'] / r['median'] for r in sel]
        cr = [r['out_mib'] / r['cmp_mib'] for r in sel]
        axd.plot(bw, cr, '-o', color=col, lw=2, ms=8, label=name, zorder=3)
        for r, b, c in zip(sel, bw, cr):
            axd.annotate(f"{r['eb']:g}", (b, c), xytext=(5, -3),
                         textcoords='offset points', fontsize=7.5, color=col)
    axd.set_yscale('log')
    axd.set_xlabel('decompression bandwidth (output MiB/s)')
    axd.set_ylabel('compression ratio')
    axd.set_title('Decompression', color=INK, pad=8)
    axd.grid(zorder=0); axd.set_axisbelow(True); axd.legend(loc='upper left')

    fig.tight_layout(rect=[0, 0.035, 1, 1.0 if SLIDE else 0.845])
    finish(fig, 'pareto_cr_bandwidth.png',
           'Pareto: compression ratio vs bandwidth',
           'Up and to the right is better. Point labels are the error bound in '
           'detector counts. Note the log CR axis.')


if __name__ == '__main__':
    main()
