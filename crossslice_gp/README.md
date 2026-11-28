# Cross-Slice GP Compression Benchmark

Slice-by-slice 2D compression augmented with a Gaussian Process cross-slice predictor.
The GP conditions on a coarse subgrid of the previously reconstructed slice to predict the
current slice, reducing residual entropy before QoZ compression.

## Method

For a 3D volume stored slice-by-slice along the z axis:

**Slice z = 0** — compressed with plain QoZ (`-q 4`, absolute error bound).

**Slice z ≥ 1:**
1. Sample a coarse grid of the reconstructed z-1 slice (stride `max_step=32`,
   giving 16×16 = 256 points on a 500×500 slice).
2. Fit a Matérn-5/2 GP to those coarse values (hyperparameters: length scale
   `ls_xy`, process variance `sig2`; fit by marginal-likelihood optimisation on
   the same coarse grid every `refit_every=10` slices).
3. Predict the full current slice (500×500) via GP posterior mean — this is a
   purely spatial 2D interpolation that exploits temporal smoothness in physical
   fields.
4. Compress the residuals `slice_z − GP_pred` with QoZ at the same absolute EB.
   Reconstruction error is bounded by the same EB as the baseline.
5. Store a 16-byte header per slice (ls_xy + sig2 as float64).

**Sparsity gate:** When more than 50% of the coarse-grid values from z-1 are
within `eb_abs` of the minimum (e.g. cloud water mixing ratio in log-space,
where ~97% of the domain is at background level), the cross-slice GP prediction
is uninformative. Such slices fall back to plain QoZ with no overhead.

## Compression guarantee

Because QoZ is applied to residuals with the **same absolute EB** used for the
baseline, the maximum pointwise reconstruction error is identical to plain QoZ.

## Experimental Setup

- **Dataset:** Miranda atmospheric simulation (100 × 500 × 500 float32 volume)
- **Fields:**
  | Field | Type | Dynamic range |
  |-------|------|---------------|
  | U | horizontal velocity (smooth) | 92.58 |
  | W | vertical velocity (turbulent) | 16.57 |
  | QCLOUD | cloud water mixing ratio (log-transform applied) | 5.327 |
- **Error bounds (relative):** 1×10⁻², 1×10⁻³, 1×10⁻⁴
- **Baseline:** QoZ `-q 4` (multi-level interpolation predictor), slice-by-slice 2D
- **Coarse grid:** max_step=32 → 256 points per 500×500 slice
- **GP refits:** every 10 slices (10 fits per field per EB)

## Results — Miranda ATM Dataset

Full log: [`results/miranda_UWQ.txt`](results/miranda_UWQ.txt)

### U (smooth, dr = 92.58) — gate never triggered

| EB | CR (qoz_2d) | CR (crossslice_gp) | ΔCR | ΔPSNR |
|------|------------|-------------------|-----|-------|
| 1e-02 | 90.16× | 91.46× | **+1.4%** | −0.06 dB |
| 1e-03 | 22.84× | 23.02× | **+0.8%** | −0.04 dB |
| 1e-04 | 8.33× | 8.34× | **+0.2%** | 0.00 dB |

### W (turbulent, dr = 16.57) — gate triggered for 1/99 slices at 1e-02

| EB | CR (qoz_2d) | CR (crossslice_gp) | ΔCR | ΔPSNR |
|------|------------|-------------------|-----|-------|
| 1e-02 | 61.13× | 60.61× | −0.9% | +0.10 dB |
| 1e-03 | 14.37× | 14.43× | **+0.4%** | −0.07 dB |
| 1e-04 | 6.07× | 6.06× | −0.2% | +0.03 dB |

### QCLOUD (sparse log-space, dr = 5.327) — gate triggered for 99/99 slices (all)

| EB | CR (qoz_2d) | CR (crossslice_gp) | ΔCR | ΔPSNR |
|------|------------|-------------------|-----|-------|
| 1e-02 | 76.99× | 76.98× | −0.0% | 0.00 dB |
| 1e-03 | 40.87× | 40.87× | 0.0% | 0.00 dB |
| 1e-04 | 21.25× | 21.25× | 0.0% | 0.00 dB |

**Key observations:**
- U (highly correlated adjacent slices): consistent CR gains (+0.2% to +1.4%) with negligible PSNR trade-off.
- W (turbulent): mixed — the GP prediction is weaker; residuals are sometimes harder to compress than the original slice. CR losses are small (< 1.6%).
- QCLOUD: sparsity gate eliminates the ~20% CR loss that would result from applying GP to a nearly constant (background) field. Performance matches plain QoZ exactly.

## Running on HPC (Polaris / PBS)

Edit the paths in `run_polaris.pbs` and submit:
```bash
qsub run_polaris.pbs
```

The PBS script runs the Miranda U/W/QCLOUD benchmark and includes commented-out
blocks for additional fields and Hurricane Isabel.

## Running locally

```bash
DATA_DIR=/path/to/data QOZ_BIN=/path/to/qoz bash run_benchmark.sh
```

Or directly:
```bash
python benchmark_crossslice_gp.py \
    --data-dir /path/to/data \
    --qoz-bin  /path/to/qoz \
    --output   results/my_run.txt \
    --fields   U,W,QCLOUD \
    --dims     100,500,500 \
    --ebs      1e-2,1e-3,1e-4 \
    --log-fields QCLOUD
```

### Key CLI options

| Option | Default | Description |
|--------|---------|-------------|
| `--fields` | `U,W,QCLOUD` | Comma-separated field names |
| `--dims` | `100,500,500` | Volume dimensions nz,ny,nx |
| `--ebs` | `1e-2,1e-3,1e-4` | Relative error bounds |
| `--log-fields` | `QCLOUD` | Fields to apply log(x + 1e-5) transform |
| `--sparse-thresh` | `0.50` | Sparsity gate threshold (fraction near-min) |
| `--max-step` | `32` | Coarse grid stride |
| `--refit-every` | `10` | GP HP refit interval (slices) |
| `--n-slices` | all | Limit slices per field (testing) |
| `--file-pattern` | `{field}f48.bin.f32` | File name pattern |

## Dependencies

- Python ≥ 3.9
- numpy, scipy
- QoZ binary (`-q 4` multi-level interpolation mode)
- `hybrid_qoz_gp_v2.py` (included in this directory)

## Files

```
crossslice_gp/
├── README.md                    # this file
├── benchmark_crossslice_gp.py  # main benchmark script (HPC-ready, CLI)
├── hybrid_qoz_gp_v2.py         # GP core: coarse grid, HP fitting, batched prediction
├── run_polaris.pbs              # PBS job script for Polaris
├── run_benchmark.sh             # local convenience wrapper
└── results/
    └── miranda_UWQ.txt          # Miranda U/W/QCLOUD results (100×500×500)
```
