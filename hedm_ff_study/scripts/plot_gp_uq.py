#!/usr/bin/env python3
"""
UQ figures: is the GP's pointwise uncertainty worth anything?

Three panels per question:
  fig12  distribution of posterior sd per dataset -- is it informative at all?
  fig13  predicted sd vs realised |error| -- does it track the truth?
  fig14  calibration curve: nominal vs empirical coverage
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
COLORS = {'HEDM (dark-sub)': '#2a78d6', 'Miranda density': '#eb6834',
          'Isabel U': '#1baf7a'}
C_REF = '#e34948'
INK, INK2 = '#0b0b0b', '#3d3d3d'
SLIDE = '--slide' in sys.argv

plt.rcParams.update({
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'savefig.facecolor': 'white', 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.01,
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'axes.linewidth': 0.6, 'axes.edgecolor': '#444444',
    'lines.linewidth': 1.2, 'lines.markersize': 3.0,
    'legend.frameon': False, 'axes.spines.top': False,
    'axes.spines.right': False, 'grid.color': '#dddddd',
    'grid.linewidth': 0.5, 'axes.grid': True, 'axes.axisbelow': True,
})


def save(fig, name):
    n = name + ('_slide' if SLIDE else '')
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'{n}.{ext}', dpi=400 if ext == 'png' else None)
    plt.close(fig); print(f'  {n}.pdf')


def main():
    rows = json.loads((RES / 'gp_uq.json').read_text())
    raw = np.load(RES / 'gp_uq_raw.npz')
    names = [r['dataset'] for r in rows]

    # ── fig12: is the posterior sd informative at all? ───────────────────
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.1))
    for ax, nm in zip(axes, names):
        sd = raw[f'{nm}|sd']
        c = COLORS.get(nm, '#888')
        spread = sd.max() - sd.min()
        if spread < 1e-9 * max(abs(sd.max()), 1e-30):
            ax.axvline(sd[0], color=c, lw=2)
            ax.text(0.5, 0.55, 'CONSTANT\n(no information)', ha='center',
                    transform=ax.transAxes, fontsize=7.5, color=C_REF)
            ax.set_xlim(sd[0] * 0.9, sd[0] * 1.1)
        else:
            ax.hist(sd, bins=40, color=c, edgecolor='none')
        ax.set_title(nm, fontsize=8, color=INK)
        ax.set_xlabel('GP posterior sd')
        rel = spread / max(np.median(sd), 1e-30)
        ax.text(0.03, 0.93, f'spread/median = {rel:.3f}', fontsize=6.5,
                color=INK2, transform=ax.transAxes, va='top')
    axes[0].set_ylabel('count')
    fig.tight_layout(pad=0.3)
    save(fig, 'fig12_uq_spread')

    # ── fig13: does predicted sd track realised error? ───────────────────
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.3))
    for ax, nm, r in zip(axes, names, rows):
        sd, err = raw[f'{nm}|sd'], raw[f'{nm}|err']
        c = COLORS.get(nm, '#888')
        ax.plot(sd, err, '.', ms=1.6, alpha=0.35, color=c, rasterized=True)
        if sd.max() - sd.min() > 1e-12:
            qs = np.quantile(sd, np.linspace(0, 1, 9))
            mids, meds = [], []
            for a, b in zip(qs[:-1], qs[1:]):
                m = (sd >= a) & (sd <= b)
                if m.sum() > 5:
                    mids.append(0.5 * (a + b)); meds.append(np.median(err[m]))
            ax.plot(mids, meds, '-o', color=INK, lw=1.3, ms=3,
                    label='binned median')
            ax.legend(loc='upper left')
        ax.set_title(nm, fontsize=8, color=INK)
        ax.set_xlabel('predicted sd')
        ax.text(0.97, 0.05, f"Spearman {r['spearman']:+.2f}", ha='right',
                fontsize=7, color=C_REF if abs(r['spearman']) < 0.2 else INK2,
                transform=ax.transAxes)
    axes[0].set_ylabel('realised |error|')
    fig.tight_layout(pad=0.3)
    save(fig, 'fig13_uq_calibration')

    # ── fig14: coverage ──────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    nominal = [0.683, 0.954]
    x = np.arange(len(nominal)); w = 0.26
    for i, (nm, r) in enumerate(zip(names, rows)):
        emp = [r['coverage_1sigma'], r['coverage_2sigma']]
        ax.bar(x + (i - 1) * w, emp, w, label=nm,
               color=COLORS.get(nm, '#888'), zorder=3)
    for xi, nv in zip(x, nominal):
        ax.plot([xi - 1.6 * w, xi + 1.6 * w], [nv, nv], color=C_REF,
                lw=1.4, ls='--', zorder=4)
    ax.text(x[-1] + 1.7 * w, nominal[-1], 'nominal', color=C_REF,
            fontsize=6.5, va='center')
    ax.set_xticks(x); ax.set_xticklabels([r'$1\sigma$ (68.3 %)',
                                          r'$2\sigma$ (95.4 %)'])
    ax.set_ylabel('empirical coverage'); ax.set_ylim(0, 1.0)
    ax.legend(loc='upper left', fontsize=6.5)
    fig.tight_layout(pad=0.3)
    save(fig, 'fig14_uq_coverage')


if __name__ == '__main__':
    print(f'writing to {OUT}/')
    main()
