#!/usr/bin/env python3
"""
Peak-restricted quality metrics for FF-HEDM compression.

Why these exist
---------------
Only ~0.11 % of voxels in a dark-subtracted frame sit above the MIDAS
`RingThresh` detection threshold. Whole-volume PSNR therefore measures how
well the *background* was compressed and says almost nothing about the peaks,
which carry all the science. Measured on one frame at eb = 8 counts:

    PSNR whole frame   62.48 dB      <- the usual headline number
    PSNR peaks only    54.43 dB      <- 8 dB worse
    PSNR background    62.50 dB      <- indistinguishable from the total

These metrics are a proxy for the real application metric (does MIDAS recover
the same grains?), which needs the parameter file and a MIDAS run. They are
NOT a substitute -- peak finding does connected-component analysis and
sub-pixel fitting, not thresholding. But they are computable today and they
detect the failure modes that matter:

  * peaks LOST        -- a real reflection falls below threshold -> missing grain
  * peaks GAINED      -- noise pushed above threshold -> spurious candidates
  * intensity error   -- grain size / structure factor fitting degrades
  * centroid shift    -- orientation and strain degrade

Peak definition: connected components (26-connectivity in 3-D, 8 in 2-D) of
voxels above `ring_thresh`, with at least `min_voxels` members. This mirrors
how a peak finder groups voxels, rather than counting voxels independently.
"""
from __future__ import annotations

import numpy as np

try:
    from scipy import ndimage
    _HAVE_SCIPY = True
except ImportError:                                           # pragma: no cover
    _HAVE_SCIPY = False

__all__ = ['peak_mask', 'label_peaks', 'peak_metrics']


def peak_mask(vol: np.ndarray, ring_thresh: float) -> np.ndarray:
    return vol > ring_thresh


def label_peaks(vol: np.ndarray, ring_thresh: float, min_voxels: int = 2):
    """Connected-component peaks above threshold. Returns (labels, n)."""
    if not _HAVE_SCIPY:
        raise RuntimeError('scipy is required for connected-component peaks')
    structure = ndimage.generate_binary_structure(vol.ndim, vol.ndim)  # full conn.
    lab, n = ndimage.label(vol > ring_thresh, structure=structure)
    if min_voxels > 1 and n:
        sizes = np.bincount(lab.ravel())
        too_small = np.flatnonzero(sizes < min_voxels)
        if too_small.size:
            lab[np.isin(lab, too_small)] = 0
            lab, n = ndimage.label(lab > 0, structure=structure)
    return lab, n


def _psnr(a, b, mask=None):
    if mask is not None:
        if not mask.any():
            return float('nan')
        a, b = a[mask], b[mask]
    e = (a.astype(np.float64) - b.astype(np.float64))
    mse = float((e ** 2).mean())
    rng = float(a.max() - a.min()) if a.size else 0.0
    if mse == 0:
        return float('inf')
    if rng <= 0:
        return float('nan')
    return 20 * np.log10(rng) - 10 * np.log10(mse)


def peak_metrics(orig: np.ndarray, dec: np.ndarray, ring_thresh: float = 10.0,
                 min_voxels: int = 2, match_radius: float = 2.0) -> dict:
    """Compare reconstructed against original, restricted to peak regions.

    match_radius: a peak in `dec` is matched to one in `orig` if their
    centroids are within this distance (voxels).
    """
    o = np.asarray(orig, dtype=np.float32)
    d = np.asarray(dec, dtype=np.float32)
    m_o = peak_mask(o, ring_thresh)
    m_d = peak_mask(d, ring_thresh)
    err = np.abs(o.astype(np.float64) - d.astype(np.float64))

    out = {
        'ring_thresh': ring_thresh,
        'frac_above_thresh': float(m_o.mean()),
        'n_voxels_above_orig': int(m_o.sum()),
        'n_voxels_above_dec': int(m_d.sum()),
        'voxel_count_change_pct': (100.0 * (int(m_d.sum()) - int(m_o.sum()))
                                   / max(int(m_o.sum()), 1)),
        # fidelity, split by region -- the headline number hides the peak error
        'psnr_all': _psnr(o, d),
        'psnr_peak': _psnr(o, d, m_o),
        'psnr_background': _psnr(o, d, ~m_o),
        'maxerr_all': float(err.max()),
        'maxerr_peak': float(err[m_o].max()) if m_o.any() else float('nan'),
        'maxerr_background': float(err[~m_o].max()),
    }

    if not _HAVE_SCIPY:
        return out

    lo, n_o = label_peaks(o, ring_thresh, min_voxels)
    ld, n_d = label_peaks(d, ring_thresh, min_voxels)
    out['n_peaks_orig'] = n_o
    out['n_peaks_dec'] = n_d
    out['peak_count_change_pct'] = 100.0 * (n_d - n_o) / max(n_o, 1)
    if n_o == 0:
        return out

    idx_o = np.arange(1, n_o + 1)
    idx_d = np.arange(1, n_d + 1) if n_d else np.array([], dtype=int)
    cen_o = np.array(ndimage.center_of_mass(o, lo, idx_o))
    sum_o = np.array(ndimage.sum(o, lo, idx_o))
    if n_d:
        cen_d = np.array(ndimage.center_of_mass(d, ld, idx_d))
        sum_d = np.array(ndimage.sum(d, ld, idx_d))
    else:
        cen_d = np.zeros((0, o.ndim)); sum_d = np.zeros(0)

    # nearest-centroid matching within match_radius
    matched_o, matched_d, shifts, dints = [], [], [], []
    if n_d:
        for i, c in enumerate(cen_o):
            dist = np.linalg.norm(cen_d - c, axis=1)
            j = int(np.argmin(dist))
            if dist[j] <= match_radius and j not in matched_d:
                matched_o.append(i); matched_d.append(j)
                shifts.append(float(dist[j]))
                if sum_o[i] != 0:
                    dints.append(float(abs(sum_d[j] - sum_o[i]) / abs(sum_o[i])))

    out['n_peaks_matched'] = len(matched_o)
    out['n_peaks_lost'] = int(n_o - len(matched_o))
    out['n_peaks_spurious'] = int(n_d - len(matched_d))
    out['pct_peaks_lost'] = 100.0 * (n_o - len(matched_o)) / n_o
    out['pct_peaks_spurious'] = 100.0 * (n_d - len(matched_d)) / max(n_d, 1)
    out['centroid_shift_mean'] = float(np.mean(shifts)) if shifts else float('nan')
    out['centroid_shift_max'] = float(np.max(shifts)) if shifts else float('nan')
    out['intensity_err_mean_pct'] = (100.0 * float(np.mean(dints))
                                     if dints else float('nan'))
    out['intensity_err_max_pct'] = (100.0 * float(np.max(dints))
                                    if dints else float('nan'))
    return out


def format_row(m: dict) -> str:
    return (f"peaks {m.get('n_peaks_orig','-'):>6} -> {m.get('n_peaks_dec','-'):>6} "
            f"({m.get('peak_count_change_pct',float('nan')):+6.1f}%)  "
            f"lost {m.get('pct_peaks_lost',float('nan')):5.1f}%  "
            f"spurious {m.get('pct_peaks_spurious',float('nan')):5.1f}%  | "
            f"PSNR all {m['psnr_all']:6.2f} peak {m['psnr_peak']:6.2f}  | "
            f"shift {m.get('centroid_shift_mean',float('nan')):5.2f}px  "
            f"I-err {m.get('intensity_err_mean_pct',float('nan')):5.2f}%")
