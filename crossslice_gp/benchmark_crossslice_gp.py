#!/usr/bin/env python3
"""
benchmark_crossslice_gp.py
Cross-slice GP prediction for 2D slice-by-slice compression.

Direction 1: For each slice z >= 1, a GP trained on a coarse subgrid of the
reconstructed previous slice (z-1) is used to predict the current slice (z).
QoZ compresses the residuals with the same absolute error bound.  The header
overhead is 16 bytes/slice (ls_xy + sig2 as float64).

Sparsity gate: when >SPARSE_THRESH fraction of the previous-slice coarse-grid
values are within eb_abs of the minimum (e.g. cloud-water mixing ratio in
log-space), the cross-slice prediction is uninformative and the slice falls back
to plain QoZ at no overhead penalty.

Usage
-----
python benchmark_crossslice_gp.py \\
    --data-dir  /path/to/data \\
    --qoz-bin   /path/to/qoz \\
    --output    results/my_dataset.txt \\
    --fields    U,W,QCLOUD \\
    --dims      100,500,500 \\
    --ebs       1e-2,1e-3,1e-4 \\
    [--log-fields QCLOUD] \\
    [--sparse-thresh 0.5] \\
    [--max-step 32] \\
    [--refit-every 10] \\
    [--n-slices 10]           # limit slices per field (testing only)

Field files are expected at <data-dir>/<FIELD>f48.bin.f32 by default.
Override with --file-pattern, e.g. "--file-pattern {field}.f32".

Dependencies: numpy, scipy  (hybrid_qoz_gp_v2.py must be on the Python path
or in the same directory).
"""
import sys, os, time, math, argparse, subprocess, tempfile
import numpy as np
from pathlib import Path

# ── import GP helpers (same directory or on PYTHONPATH) ───────────────────────
_here = Path(__file__).parent.resolve()
sys.path.insert(0, str(_here))
from hybrid_qoz_gp_v2 import get_coarse_grid, fit_gp_hps, gp_predict_mean_batched


# ── constants ─────────────────────────────────────────────────────────────────
LOG_EPS      = 1e-5
HEADER_BYTES = 16    # ls_xy (f64) + sig2 (f64) per slice (z >= 1)
BATCH_GP     = 5000  # points per GP prediction batch


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="Cross-slice GP benchmark vs plain QoZ 2D baseline")
    p.add_argument("--data-dir",      required=True,
                   help="Directory containing field binary files")
    p.add_argument("--qoz-bin",       required=True,
                   help="Path to QoZ executable")
    p.add_argument("--output",        default="crossslice_results.txt",
                   help="Output log file (also tee'd to stdout)")
    p.add_argument("--fields",        default="U,W,QCLOUD",
                   help="Comma-separated field names")
    p.add_argument("--dims",          default="100,500,500",
                   help="Volume dimensions as nz,ny,nx")
    p.add_argument("--ebs",           default="1e-2,1e-3,1e-4",
                   help="Comma-separated relative error bounds")
    p.add_argument("--log-fields",    default="QCLOUD",
                   help="Comma-separated fields to apply log(x + LOG_EPS) transform")
    p.add_argument("--sparse-thresh", type=float, default=0.50,
                   help="Sparsity gate threshold (fraction near-min; default 0.50)")
    p.add_argument("--max-step",      type=int, default=32,
                   help="Coarse grid stride (default 32 → 16x16 pts on 500x500)")
    p.add_argument("--refit-every",   type=int, default=10,
                   help="GP hyperparameter refit interval in slices (default 10)")
    p.add_argument("--n-slices",      type=int, default=None,
                   help="Limit to first N slices per field (testing only)")
    p.add_argument("--file-pattern",  default="{field}f48.bin.f32",
                   help="File name pattern; {field} is replaced by field name")
    return p.parse_args()


# ── helpers ───────────────────────────────────────────────────────────────────
def run_qoz_2d(slc: np.ndarray, eb_abs: float, tmpd: Path,
               tag: str, qoz_bin: str, ny: int, nx: int):
    """Compress + decompress one 2D slice with QoZ.  Returns (bytes, recon)."""
    f_in  = tmpd / f"{tag}_in.f32"
    f_cmp = tmpd / f"{tag}.cmp"
    f_dec = tmpd / f"{tag}_dec.f32"
    slc.astype(np.float32).tofile(f_in)
    r = subprocess.run(
        [qoz_bin, "-f", "-i", str(f_in), "-z", str(f_cmp),
         "-M", "ABS", str(eb_abs), "-q", "4", "-2", str(ny), str(nx)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode(errors="replace")[:300])
    cmp_bytes = f_cmp.stat().st_size
    r = subprocess.run(
        [qoz_bin, "-f", "-z", str(f_cmp), "-o", str(f_dec), "-2", str(ny), str(nx)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode(errors="replace")[:300])
    dec = np.fromfile(f_dec, dtype=np.float32).reshape(ny, nx).astype(np.float64)
    return cmp_bytes, dec


def psnr(data, recon, dr):
    mse = float(np.mean((data - recon) ** 2))
    return 20.0 * math.log10(dr / math.sqrt(mse)) if mse > 0 else float("inf")


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    data_dir     = Path(args.data_dir)
    qoz_bin      = args.qoz_bin
    fields       = [f.strip() for f in args.fields.split(",")]
    dims         = tuple(int(d) for d in args.dims.split(","))    # nz, ny, nx
    ebs          = [float(e) for e in args.ebs.split(",")]
    log_fields   = {f.strip() for f in args.log_fields.split(",")} if args.log_fields else set()
    sparse_thresh = args.sparse_thresh
    max_step     = args.max_step
    refit_every  = args.refit_every
    nz, ny, nx   = dims
    N            = nz * ny * nx

    outfile = open(args.output, "w")

    def emit(line=""):
        print(line)
        print(line, file=outfile, flush=True)

    emit(f"QoZ binary   : {qoz_bin}")
    emit(f"Direction 1  : Cross-slice GP (z-1 coarse grid → z full grid as residual predictor)")
    n_coarse_pts = len(np.arange(0, ny, max_step)) * len(np.arange(0, nx, max_step))
    emit(f"Coarse grid  : max_step={max_step} ({n_coarse_pts} pts)  refit_every={refit_every} slices")
    emit(f"Header       : {HEADER_BYTES} bytes/slice (z>=1 only: ls_xy+sig2)")
    emit(f"Sparsity gate: fall back to plain QoZ if >={sparse_thresh*100:.0f}% of prev-slice coarse pts near-min")
    emit()

    # Pre-build full grid coordinates once (ny × nx)
    _gy, _gx = np.meshgrid(np.arange(ny, dtype=np.float32),
                            np.arange(nx, dtype=np.float32), indexing="ij")
    full_coords = np.stack([_gy.ravel(), _gx.ravel()], axis=1)   # (ny*nx, 2)

    with tempfile.TemporaryDirectory() as _tmpd:
        tmpd = Path(_tmpd)
        flat_idx, coarse_coords = get_coarse_grid((ny, nx), max_step)

        for field_name in fields:
            fpath = data_dir / args.file_pattern.replace("{field}", field_name)
            if not fpath.exists():
                emit(f"SKIP {field_name}: file not found ({fpath})")
                continue

            is_log   = field_name in log_fields
            data_raw = np.fromfile(fpath, dtype=np.float32).reshape(dims)
            if is_log:
                data_in = np.log(data_raw.astype(np.float64) + LOG_EPS)
            else:
                data_in = data_raw.astype(np.float64)
            dr       = float(np.ptp(data_in))
            n_slices = nz if args.n_slices is None else min(args.n_slices, nz)

            emit(f"\n{'='*72}")
            emit(f"Field: {field_name}  dr={dr:.4g}" + ("  [log-space]" if is_log else ""))
            emit(f"\n  {'EB':>6}  {'method':>24}  {'CR':>8}  {'PSNR(dB)':>9}  "
                 f"{'bitrate':>8}  {'time':>6}")
            emit(f"  {'-'*6}  {'-'*24}  {'-'*8}  {'-'*9}  {'-'*8}  {'-'*6}")

            data_sub = data_in[:n_slices]   # shape (n_slices, ny, nx)
            N_sub    = data_sub.size

            for eb in ebs:
                eb_abs = eb * dr

                # ── QoZ 2D baseline ───────────────────────────────────────────
                t0      = time.time()
                total_q = 0
                recon_q = np.empty_like(data_sub)
                for z in range(n_slices):
                    q_b, q_dec = run_qoz_2d(data_sub[z], eb_abs, tmpd,
                                            tag=f"q_{field_name}_{eb:.0e}_z{z:03d}",
                                            qoz_bin=qoz_bin, ny=ny, nx=nx)
                    total_q    += q_b
                    recon_q[z]  = q_dec
                t_q  = time.time() - t0
                cr_q = (N_sub * 4) / total_q
                br_q = total_q * 8 / N_sub
                ps_q = psnr(data_sub, recon_q, dr)
                emit(f"  {eb:>6.0e}  {'qoz_2d (ref)':>24}  {cr_q:>8.2f}x  "
                     f"{ps_q:>9.2f}  {br_q:>8.4f}  {t_q:>5.1f}s")

                # ── Cross-slice GP ────────────────────────────────────────────
                t0                = time.time()
                total_cs          = 0
                recon_cs          = np.empty_like(data_sub)
                cached_hp         = None
                last_refit        = -1
                n_sparse_fallback = 0

                for z in range(n_slices):
                    slc = data_sub[z].astype(np.float64)

                    # z=0: plain QoZ, no previous slice
                    if z == 0:
                        q_b, q_dec = run_qoz_2d(slc, eb_abs, tmpd,
                                                 tag=f"cs_{field_name}_{eb:.0e}_z{z:03d}",
                                                 qoz_bin=qoz_bin, ny=ny, nx=nx)
                        total_cs   += q_b
                        recon_cs[z] = q_dec
                        continue

                    # Sparsity gate
                    prev_coarse   = recon_cs[z - 1].ravel()[flat_idx].astype(np.float64)
                    near_min_frac = float(np.mean(
                        np.abs(prev_coarse - prev_coarse.min()) < eb_abs))
                    if near_min_frac > sparse_thresh:
                        q_b, q_dec = run_qoz_2d(slc, eb_abs, tmpd,
                                                 tag=f"cs_{field_name}_{eb:.0e}_z{z:03d}",
                                                 qoz_bin=qoz_bin, ny=ny, nx=nx)
                        total_cs          += q_b
                        recon_cs[z]        = q_dec
                        n_sparse_fallback += 1
                        continue

                    # Refit GP hyperparameters periodically
                    if cached_hp is None or (z - last_refit) >= refit_every:
                        coarse_vals = slc.ravel()[flat_idx].astype(np.float64)
                        ls_xy, _, sig2 = fit_gp_hps(coarse_coords, coarse_vals)
                        cached_hp  = (ls_xy, sig2)
                        last_refit = z
                    ls_xy, sig2 = cached_hp

                    # GP prediction from coarse grid of reconstructed z-1
                    gp_pred = gp_predict_mean_batched(
                        coarse_coords.astype(np.float64),
                        prev_coarse,
                        full_coords.astype(np.float64),
                        ls_xy=ls_xy, ls_z=ls_xy, sig2=sig2,
                        batch_size=BATCH_GP,
                    ).reshape(ny, nx)

                    # QoZ on residuals
                    residuals = slc - gp_pred
                    res_b, res_dec = run_qoz_2d(residuals, eb_abs, tmpd,
                                                tag=f"cs_{field_name}_{eb:.0e}_z{z:03d}",
                                                qoz_bin=qoz_bin, ny=ny, nx=nx)
                    total_cs   += HEADER_BYTES + res_b
                    recon_cs[z] = gp_pred + res_dec

                t_cs  = time.time() - t0
                cr_cs = (N_sub * 4) / total_cs
                br_cs = total_cs * 8 / N_sub
                ps_cs = psnr(data_sub, recon_cs, dr)
                delta_cr   = (cr_cs - cr_q) / cr_q * 100
                delta_psnr = ps_cs - ps_q
                sparse_note = (f"  [sparse_fallback={n_sparse_fallback}/{n_slices-1}]"
                               if n_sparse_fallback > 0 else "")
                emit(f"  {eb:>6.0e}  {'crossslice_gp':>24}  {cr_cs:>8.2f}x  "
                     f"{ps_cs:>9.2f}  {br_cs:>8.4f}  {t_cs:>5.1f}s{sparse_note}")
                emit(f"         [ΔCR={delta_cr:+.1f}%  ΔPSNR={delta_psnr:+.2f} dB vs qoz_2d]")

                emit()
                sys.stdout.flush()

    emit("\nDone.")
    outfile.close()


if __name__ == "__main__":
    main()
