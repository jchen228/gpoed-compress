#!/usr/bin/env python3
"""
Spatial UQ fields: where does the GP think it is uncertain, and is it right?

For one 2-D slice per dataset, fits the GP exactly as the compressor does,
then predicts mean and variance on a dense grid so the posterior sd can be
shown as an image next to the realised |error| and the anchor positions.

The question the figure answers at a glance: does the sd field follow the
DATA (useful) or only the ANCHOR GEOMETRY (useless)? For a standard GP the
posterior variance is value-independent, so the honest expectation is the
latter -- and a regular coarse grid makes it worse.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src' / 'gpoed-compress' / 'hybrid_qoz_experiment'))
sys.path.insert(0, str(ROOT / 'share'))
sys.path.insert(0, str(ROOT / 'scripts'))
import hybrid_qoz_gp as H
from gp_uq import gp_mean_var

OUT = ROOT / 'paper_figs'
OUT.mkdir(exist_ok=True)
SLIDE = '--slide' in sys.argv

plt.rcParams.update({
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'figure.facecolor': 'white', 'savefig.facecolor': 'white',
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    'axes.linewidth': 0.6,
})


def one_slice():
    import ge5io
    D = ROOT / 'data'
    dark = ge5io.read_dark(str(D / 'park_ss_ff_270MPa_000510.edf.dark'))
    mm, _ = ge5io.open_ge5(str(D / 'park_ss_ff_270MPa_000510.edf.ge5'))
    # downsample HEDM 4x for a legible figure; the structure is preserved
    hedm = (np.ascontiguousarray(mm[720], dtype=np.float32) - dark)[::4, ::4]
    v = np.fromfile(D / 'miranda' / 'density.d64',
                    dtype=np.float64).reshape(256, 384, 384)
    mir = np.ascontiguousarray(v[128], dtype=np.float32)
    u = np.fromfile(D / 'isabel' / 'Uf48.bin.f32',
                    dtype=np.float32).reshape(100, 500, 500)
    return [('HEDM (dark-sub)', hedm), ('Miranda density', mir),
            ('Isabel U', np.ascontiguousarray(u[50]))]


def fit_and_predict(data, anchor_frac=0.10):
    h = H.HybridQoZGP(qoz_bin='unused', anchor_frac=anchor_frac,
                      max_step=0, gp_levels=2)
    dims = data.shape
    ms = h._effective_max_step(dims)
    flat, coords = H.get_coarse_grid(dims, ms)
    coords = coords.astype(np.float64)
    vals = data.ravel()[flat].astype(np.float64)
    hp = H.fit_gp_hps(coords, vals, backend='numpy')
    n_anc = max(1, int(anchor_frac * len(coords)))
    anc = H.rp_cholesky_select(coords, *hp, n_anc)

    # dense prediction grid (sub-sample the full slice so this stays cheap)
    step = max(dims[0] // 128, 1)
    ys = np.arange(0, dims[0], step)
    xs = np.arange(0, dims[1], step)
    YY, XX = np.meshgrid(ys, xs, indexing='ij')
    pred_c = np.stack([YY.ravel(), XX.ravel()], axis=1).astype(np.float64)
    mean, var = gp_mean_var(coords[anc], vals[anc], pred_c, *hp)
    shape = (len(ys), len(xs))
    truth = data[np.ix_(ys, xs)].astype(np.float64)
    return (truth, mean.reshape(shape), np.sqrt(var).reshape(shape),
            coords[anc], ys, xs, ms, len(coords), n_anc)


def main():
    rows = one_slice()
    fig, axes = plt.subplots(len(rows), 4, figsize=(7.0, 1.95 * len(rows)),
                             gridspec_kw={'wspace': 0.08, 'hspace': 0.18})
    for r, (name, data) in enumerate(rows):
        truth, mean, sd, anc, ys, xs, ms, nc, na = fit_and_predict(data)
        err = np.abs(mean - truth)

        a = axes[r, 0]
        a.imshow(truth, cmap='magma', interpolation='nearest',
                 vmin=np.percentile(truth, 1), vmax=np.percentile(truth, 99.5))
        a.set_ylabel(name, fontsize=7.5)
        if r == 0:
            a.set_title('data', fontsize=8)

        a = axes[r, 1]
        im = a.imshow(sd, cmap='viridis', interpolation='nearest')
        # anchors, mapped into the sub-sampled grid
        a.plot((anc[:, 1] - xs[0]) / (xs[1] - xs[0]),
               (anc[:, 0] - ys[0]) / (ys[1] - ys[0]),
               'o', ms=1.6, mfc='none', mec='white', mew=0.5)
        if r == 0:
            a.set_title('GP posterior sd\n(white = anchors)', fontsize=8)
        rel = (sd.max() - sd.min()) / max(np.median(sd), 1e-30)
        a.text(0.03, 0.04, f'spread/med {rel:.3f}', transform=a.transAxes,
               fontsize=6, color='white')
        plt.colorbar(im, ax=a, fraction=0.046, pad=0.02).ax.tick_params(
            labelsize=5.5)

        a = axes[r, 2]
        im = a.imshow(err, cmap='viridis', interpolation='nearest',
                      vmax=np.percentile(err, 99))
        if r == 0:
            a.set_title('realised |error|', fontsize=8)
        plt.colorbar(im, ax=a, fraction=0.046, pad=0.02).ax.tick_params(
            labelsize=5.5)

        a = axes[r, 3]
        sdn = (sd - sd.mean()) / (sd.std() + 1e-30)
        ern = (err - err.mean()) / (err.std() + 1e-30)
        im = a.imshow(ern - sdn, cmap='RdBu_r', interpolation='nearest',
                      vmin=-3, vmax=3)
        if r == 0:
            a.set_title('error $-$ sd\n(standardised)', fontsize=8)
        c = np.corrcoef(sd.ravel(), err.ravel())[0, 1]
        a.text(0.03, 0.04, f'r = {c:+.2f}', transform=a.transAxes,
               fontsize=6, color='black')
        plt.colorbar(im, ax=a, fraction=0.046, pad=0.02).ax.tick_params(
            labelsize=5.5)

        for a in axes[r]:
            a.set_xticks([]); a.set_yticks([])
        print(f'  {name}: max_step={ms} n_coarse={nc} anchors={na} '
              f'sd spread/med={rel:.4f} corr={c:+.3f}')

    n = 'fig15_uq_field' + ('_slide' if SLIDE else '')
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'{n}.{ext}', dpi=400 if ext == 'png' else None)
    plt.close(fig)
    print(f'  {n}.pdf')


if __name__ == '__main__':
    print(f'writing to {OUT}/')
    main()
