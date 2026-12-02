#!/usr/bin/env python3
"""
Pointwise uncertainty quantification from the GP pre-pass.

The GP gives a posterior VARIANCE as well as a mean:

    var(x*) = k(x*,x*) - k(x*,A) K_AA^-1 k(A,x*)

Plain QoZ offers nothing comparable -- it has an error *bound*, but no
per-voxel estimate of where the reconstruction is least trustworthy. So this
is a genuine capability the hybrid adds, not just a ratio improvement.

IMPORTANT CAVEAT, stated up front: for a standard GP the posterior variance
depends only on the kernel and the ANCHOR GEOMETRY -- not on the observed
values. It therefore encodes "how far am I from an anchor", not "is this a
hard voxel to predict". Whether that correlates with the actual reconstruction
error is an empirical question, and the calibration panel answers it honestly
rather than assuming it does.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src' / 'gpoed-compress' / 'hybrid_qoz_experiment'))
sys.path.insert(0, str(ROOT / 'share'))
import hybrid_qoz_gp as H


def gp_mean_var(anc_coords, anc_vals, pred_coords, ls_xy, ls_z, sig2,
                nugget=1e-10):
    """GP posterior mean AND variance at pred_coords."""
    K_aa = H._matern52(anc_coords, anc_coords, ls_xy, ls_z, sig2)
    K_aa += (nugget + 1e-6) * np.eye(len(anc_coords))
    K_pa = H._matern52(pred_coords, anc_coords, ls_xy, ls_z, sig2)
    L = np.linalg.cholesky(K_aa)
    alp = np.linalg.solve(L.T, np.linalg.solve(L, anc_vals))
    mean = K_pa @ alp
    # var = k** - || L^-1 k_*A ||^2 ; k** = sig2 for a stationary kernel
    V = np.linalg.solve(L, K_pa.T)                 # (n_anc, n_pred)
    var = sig2 - (V ** 2).sum(axis=0)
    return mean, np.maximum(var, 0.0)


def analyse(data, label, anchor_frac=0.10, max_step=0):
    """Fit the GP as the compressor would, then report mean/var vs truth."""
    h = H.HybridQoZGP(qoz_bin='unused', anchor_frac=anchor_frac,
                      max_step=max_step, gp_levels=2)
    dims = data.shape
    ms = h._effective_max_step(dims)
    flat, coords = H.get_coarse_grid(dims, ms)
    coords = coords.astype(np.float64)
    vals = data.ravel()[flat].astype(np.float64)

    hp = H.fit_gp_hps(coords, vals, backend='numpy')
    n_anc = max(1, int(anchor_frac * len(coords)))
    anc = H.rp_cholesky_select(coords, *hp, n_anc)
    mask = np.ones(len(coords), bool); mask[anc] = False

    mean, var = gp_mean_var(coords[anc], vals[anc], coords[mask], *hp)
    sd = np.sqrt(var)
    truth = vals[mask]
    err = np.abs(mean - truth)

    ok = np.isfinite(sd) & np.isfinite(err) & (sd > 0)
    z = (mean[truth == truth] - truth)[ok] / sd[ok]          # standardised residual
    out = dict(
        dataset=label, n_coarse=int(len(coords)), n_anchors=int(n_anc),
        max_step=int(ms), ls_xy=hp[0], ls_z=hp[1], sig2=hp[2],
        sd_min=float(sd.min()), sd_med=float(np.median(sd)),
        sd_max=float(sd.max()),
        err_med=float(np.median(err)), err_max=float(err.max()),
        # calibration: if the GP's uncertainty is honest, |z| ~ 1 and the
        # 95% interval should cover ~95% of points
        z_abs_med=float(np.median(np.abs(z))),
        coverage_1sigma=float((np.abs(z) <= 1).mean()),
        coverage_2sigma=float((np.abs(z) <= 2).mean()),
        # does predicted sd actually track realised error?
        corr_sd_err=float(np.corrcoef(sd[ok], err[ok])[0, 1]),
        spearman=float(_spearman(sd[ok], err[ok])),
    )
    return out, sd[ok], err[ok]


def _spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def load_datasets():
    import ge5io
    D = ROOT / 'data'
    out = []
    dark = ge5io.read_dark(str(D / 'park_ss_ff_270MPa_000510.edf.dark'))
    mm, _ = ge5io.open_ge5(str(D / 'park_ss_ff_270MPa_000510.edf.ge5'))
    out.append(('HEDM (dark-sub)',
                np.ascontiguousarray(mm[688:704], dtype=np.float32) - dark))
    v = np.fromfile(D / 'miranda' / 'density.d64',
                    dtype=np.float64).reshape(256, 384, 384)
    out.append(('Miranda density',
                np.ascontiguousarray(v[112:144], dtype=np.float32)))
    u = np.fromfile(D / 'isabel' / 'Uf48.bin.f32',
                    dtype=np.float32).reshape(100, 500, 500)
    out.append(('Isabel U', np.ascontiguousarray(u[34:66])))
    return out


if __name__ == '__main__':
    rows, raw = [], {}
    for label, data in load_datasets():
        print(f'\n=== {label}  shape={data.shape} ===', flush=True)
        r, sd, err = analyse(data, label)
        rows.append(r); raw[label] = (sd, err)
        print(f"  n_coarse={r['n_coarse']} anchors={r['n_anchors']} "
              f"max_step={r['max_step']}")
        print(f"  posterior sd : min={r['sd_min']:.4g} med={r['sd_med']:.4g} "
              f"max={r['sd_max']:.4g}")
        print(f"  |GP error|   : med={r['err_med']:.4g} max={r['err_max']:.4g}")
        print(f"  calibration  : median|z|={r['z_abs_med']:.3f}  "
              f"cover1s={100*r['coverage_1sigma']:.1f}% "
              f"cover2s={100*r['coverage_2sigma']:.1f}%")
        print(f"  sd vs error  : pearson={r['corr_sd_err']:+.3f} "
              f"spearman={r['spearman']:+.3f}")
    (ROOT / 'results' / 'gp_uq.json').write_text(json.dumps(rows, indent=2))
    np.savez(ROOT / 'results' / 'gp_uq_raw.npz',
             **{f'{k}|{n}': v for k, (s, e) in raw.items()
                for n, v in (('sd', s), ('err', e))})
    print(f"\nwrote results/gp_uq.json and gp_uq_raw.npz")
