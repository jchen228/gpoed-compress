#!/usr/bin/env python3
"""
Visual check: what does compression actually do to Bragg peaks?

Renders a real dark-subtracted detector frame alongside its decompressed
versions at several error bounds, plus signed difference maps and a 1-D cut
through a peak. Percentages tell you 10.5 % of peaks are lost at eb=8; this
shows you what that looks like.

Colour choices:
  intensity  -- perceptually uniform sequential (magma), shared scale across
                panels so they are directly comparable, log-ish norm because
                peaks are 3 orders above background
  difference -- diverging with a neutral midpoint at zero (RdBu_r), symmetric
                limits so +/- errors are visually equal
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import SymLogNorm, TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'share'))
import smoke_hybrid as sh
import ge5io

OUT = ROOT / 'paper_figs'
OUT.mkdir(exist_ok=True)
RING = 10.0
EBS = [2.0, 8.0, 32.0]

plt.rcParams.update({
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 7,
    'figure.facecolor': 'white', 'savefig.facecolor': 'white',
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    'axes.linewidth': 0.6,
})


def qoz_roundtrip(frame, eb, tmpd):
    f_in, f_cmp, f_dec = (Path(tmpd) / n for n in ('v.f32', 'v.qoz', 'v.out'))
    frame.tofile(f_in)
    rd = [str(d) for d in reversed(frame.shape)]
    df = f'-{frame.ndim}'
    for cmd in ([str(sh.QOZ_PLAIN), '-f', '-i', str(f_in), '-z', str(f_cmp),
                 '-M', 'ABS', str(eb), '-q', '4', df, *rd],
                [str(sh.QOZ_PLAIN), '-f', '-z', str(f_cmp), '-o', str(f_dec),
                 '-M', 'ABS', str(eb), '-q', '4', df, *rd]):
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.decode(errors='replace')[:200])
    return np.fromfile(f_dec, dtype=np.float32).reshape(frame.shape)


def main():
    D = ROOT / 'data'
    dark = ge5io.read_dark(str(D / 'park_ss_ff_270MPa_000510.edf.dark'))
    mm, _ = ge5io.open_ge5(str(D / 'park_ss_ff_270MPa_000510.edf.ge5'))
    frame = np.ascontiguousarray(mm[720], dtype=np.float32) - dark

    # locate a peak-dense window by coarse block counting
    k = 128
    H, W = frame.shape[0] // k * k, frame.shape[1] // k * k
    blocks = (frame[:H, :W] > RING).reshape(H // k, k, W // k, k).sum((1, 3))
    by, bx = np.unravel_index(np.argmax(blocks), blocks.shape)
    S = 180
    y0 = min(max(by * k + k // 2 - S // 2, 0), frame.shape[0] - S)
    x0 = min(max(bx * k + k // 2 - S // 2, 0), frame.shape[1] - S)
    sl = (slice(y0, y0 + S), slice(x0, x0 + S))
    print(f'peak-dense window at y={y0} x={x0} '
          f'({int(blocks[by,bx])} above-threshold voxels in its block)')

    recon = {}
    with tempfile.TemporaryDirectory() as tmpd:
        for eb in EBS:
            recon[eb] = qoz_roundtrip(frame, eb, tmpd)

    vmax = float(frame[sl].max())
    norm = SymLogNorm(linthresh=RING, vmin=0, vmax=vmax, base=10)
    n = len(EBS) + 1
    fig, axes = plt.subplots(2, n, figsize=(1.75 * n, 3.9),
                             gridspec_kw={'hspace': 0.08, 'wspace': 0.06})

    im = axes[0, 0].imshow(frame[sl], cmap='magma', norm=norm,
                           interpolation='nearest')
    axes[0, 0].set_title('original', fontsize=8)
    axes[1, 0].axis('off')
    for j, eb in enumerate(EBS, start=1):
        d = recon[eb][sl]
        axes[0, j].imshow(d, cmap='magma', norm=norm, interpolation='nearest')
        lost = int(((frame[sl] > RING) & (d <= RING)).sum())
        gain = int(((frame[sl] <= RING) & (d > RING)).sum())
        axes[0, j].set_title(f'eb = {eb:g} counts', fontsize=8)
        diff = d - frame[sl]
        lim = max(abs(diff.min()), abs(diff.max()), 1e-6)
        axes[1, j].imshow(diff, cmap='RdBu_r',
                          norm=TwoSlopeNorm(0, -lim, lim),
                          interpolation='nearest')
        axes[1, j].set_xlabel(f'$-${lost} / $+${gain} voxels\nacross threshold',
                              fontsize=6.5)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].set_ylabel('intensity', fontsize=7.5)
    axes[1, 1].set_ylabel('difference', fontsize=7.5)
    cb = fig.colorbar(im, ax=axes[0, :], fraction=0.025, pad=0.01)
    cb.ax.tick_params(labelsize=6)
    cb.set_label('counts above background', fontsize=6.5)
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'fig10_peak_visual.{ext}',
                    dpi=400 if ext == 'png' else None)
    plt.close(fig)
    print(f'  fig10_peak_visual.pdf')

    # ── 1-D cut through the brightest peak ───────────────────────────────
    py, px = np.unravel_index(np.argmax(frame[sl]), (S, S))
    row = slice(max(px - 12, 0), min(px + 13, S))
    fig, ax = plt.subplots(figsize=(3.33, 2.1))
    xs = np.arange(row.start, row.stop)
    ax.plot(xs, frame[sl][py, row], 'k-', lw=1.4, label='original')
    for eb, c in zip(EBS, ('#2a78d6', '#eb6834', '#1baf7a')):
        ax.plot(xs, recon[eb][sl][py, row], '--', lw=1.1, color=c,
                label=f'eb = {eb:g}')
    ax.axhline(RING, color='#e34948', lw=0.8, ls=':')
    ax.text(xs[0], RING * 1.3, 'RingThresh', fontsize=6.5, color='#e34948')
    ax.set_yscale('symlog', linthresh=RING)
    ax.set_xlabel('detector column'); ax.set_ylabel('counts above background')
    ax.legend(frameon=False, fontsize=6.5)
    ax.grid(alpha=0.3, lw=0.4)
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'fig11_peak_profile.{ext}',
                    dpi=400 if ext == 'png' else None)
    plt.close(fig)
    print('  fig11_peak_profile.pdf')


if __name__ == '__main__':
    main()
