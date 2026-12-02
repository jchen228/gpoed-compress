#!/usr/bin/env python3
"""
Publication figures for peak-restricted quality (ICS 2027, ACM sigconf).

Three questions these answer:
  fig7  Does whole-volume PSNR mislead?   (peak vs background vs all)
  fig8  Do peaks survive?                 (lost / spurious vs error bound)
  fig9  Are surviving peaks usable?       (centroid shift, intensity error)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / 'results', ROOT / 'paper_figs'
OUT.mkdir(exist_ok=True)

COL, FULL = 3.33, 7.00
C_PLAIN, C_HYB, C_THIRD = '#2a78d6', '#eb6834', '#1baf7a'
C_REF = '#e34948'
INK, INK2, INK3 = '#0b0b0b', '#3d3d3d', '#8a8a85'
SLIDE = '--slide' in sys.argv

plt.rcParams.update({
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'savefig.facecolor': 'white', 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.01,
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'axes.linewidth': 0.6, 'axes.edgecolor': '#444444',
    'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK2, 'ytick.color': INK2,
    'lines.linewidth': 1.2, 'lines.markersize': 3.5,
    'legend.frameon': False, 'legend.handlelength': 1.6,
    'axes.spines.top': False, 'axes.spines.right': False,
    'grid.color': '#dddddd', 'grid.linewidth': 0.5,
    'axes.grid': True, 'axes.axisbelow': True,
})
EBS = [0.5, 1, 2, 4, 8, 16, 32]
_FMT = matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}')


def eb_axis(ax):
    ax.set_xscale('log'); ax.set_xticks(EBS)
    ax.set_xticks([], minor=True); ax.xaxis.set_major_formatter(_FMT)
    ax.set_xlabel('absolute error bound (detector counts)')


def save(fig, name):
    n = name + ('_slide' if SLIDE else '')
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'{n}.{ext}', dpi=400 if ext == 'png' else None)
    plt.close(fig); print(f'  {n}.pdf')


def series(rows, meth, key):
    s = sorted([r for r in rows if r['method'] == meth], key=lambda r: r['eb'])
    return [r['eb'] for r in s], [r.get(key, float('nan')) for r in s]


def main():
    f = RES / 'peakqual.json'
    if not f.exists():
        sys.exit(f'{f} not found — run scripts/run_peakqual.py first')
    rows = json.loads(f.read_text())

    # ── fig7: the metric gap ─────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    for key, c, lab, ls in (('psnr_all', INK2, 'whole volume', '--'),
                            ('psnr_background', C_THIRD, 'background', ':'),
                            ('psnr_peak', C_REF, 'peaks only', '-')):
        x, y = series(rows, 'plain', key)
        ax.plot(x, y, ls, color=c, marker='o', label=lab, clip_on=False)
    eb_axis(ax); ax.set_ylabel('PSNR (dB)')
    ax.legend(loc='upper right')
    save(fig, 'fig7_psnr_regions')

    # ── fig8: do peaks survive ───────────────────────────────────────────
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.4), sharex=True)
    for meth, c, lab in (('plain', C_PLAIN, 'QoZ'),
                         ('hybrid', C_HYB, 'Hybrid-QoZ (GP)')):
        x, y = series(rows, meth, 'pct_peaks_lost')
        a1.plot(x, y, '-o', color=c, label=lab, clip_on=False)
        x, y = series(rows, meth, 'pct_peaks_spurious')
        a2.plot(x, y, '-o', color=c, label=lab, clip_on=False)
    for ax, ylab, ttl in ((a1, 'peaks lost (%)', 'missed reflections'),
                          (a2, 'spurious peaks (%)', 'false candidates')):
        eb_axis(ax); ax.set_ylabel(ylab); ax.set_ylim(bottom=0)
        ax.text(0.04, 0.93, ttl, transform=ax.transAxes, va='top',
                fontsize=7.5, color=INK2)
    a1.legend(loc='upper left', bbox_to_anchor=(0.0, 0.86))
    fig.tight_layout(pad=0.3)
    save(fig, 'fig8_peak_survival')

    # ── fig9: are survivors usable ───────────────────────────────────────
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.4), sharex=True)
    for meth, c, lab in (('plain', C_PLAIN, 'QoZ'),
                         ('hybrid', C_HYB, 'Hybrid-QoZ (GP)')):
        x, y = series(rows, meth, 'centroid_shift_mean')
        a1.plot(x, y, '-o', color=c, label=lab, clip_on=False)
        x, y = series(rows, meth, 'intensity_err_mean_pct')
        a2.plot(x, y, '-o', color=c, label=lab, clip_on=False)
    for ax, ylab, ttl in ((a1, 'mean centroid shift (voxels)',
                           'affects orientation / strain'),
                          (a2, 'mean integrated-intensity error (%)',
                           'affects grain size fitting')):
        eb_axis(ax); ax.set_ylabel(ylab); ax.set_ylim(bottom=0)
        ax.text(0.04, 0.93, ttl, transform=ax.transAxes, va='top',
                fontsize=7.5, color=INK2)
    a1.legend(loc='upper left', bbox_to_anchor=(0.0, 0.86))
    fig.tight_layout(pad=0.3)
    save(fig, 'fig9_peak_fidelity')


if __name__ == '__main__':
    print(f'writing to {OUT}/')
    main()
