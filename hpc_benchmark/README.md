# GP Compression Benchmark

Benchmarks two GP-based compression methods against standard baselines (QoZ HPEZ, SZ3, ZFP, TTHRESH) across multiple error bounds.

## Contents

| File/Dir | Purpose |
|---|---|
| `benchmark_comprehensive.py` | Main benchmark script |
| `run_polaris.pbs` | PBS job script for Polaris (Argonne) |
| `crossslice_gp/` | GP method implementations (imported by benchmark) |

## Prerequisites

**Compression binaries** — these must be installed and their paths passed as flags:
- `qoz` — [QoZ](https://github.com/szcompressor/QoZ) (`--qoz-bin`)
- `sz3` — [SZ3](https://github.com/szcompressor/SZ3) (`--sz3-bin`)
- `zfp` — [ZFP](https://github.com/LLNL/zfp) (`--zfp-bin`)
- `tthresh` — [TTHRESH](https://github.com/rballester/tthresh) (`--tthresh-bin`)

**Python packages:**
```
numpy scipy scikit-image
```

**Data format:** 3D fields as raw `float32` binary files, one per field (e.g. `QCLOUDf48.bin.f32`).

## Running locally

```bash
python benchmark_comprehensive.py \
  --data-dir  /path/to/data \
  --fields    QCLOUD \
  --dims      100,500,500 \
  --qoz-bin   /path/to/qoz \
  --sz3-bin   /path/to/sz3 \
  --out-dir   results/ \
  --methods   cross_slice_gp,global_slice_gp,qoz_hpez \
  --log-fields QCLOUD \
  --ebs 15 --eb-min 1e-8 --eb-max 1e-1
```

Key flags:

| Flag | Default | Description |
|---|---|---|
| `--fields` | `U,W,QCLOUD` | Comma-separated field names |
| `--dims` | `100,500,500` | Volume dims as `nz,ny,nx` |
| `--methods` | `all` | Methods to run; `all` runs every method |
| `--log-fields` | _(none)_ | Fields using log-space GP (sparse, non-negative) |
| `--ebs` | `15` | Number of error bounds (log-spaced) |
| `--eb-min/--eb-max` | `1e-8/1e-1` | Error bound range |
| `--n-anchors` | `300` | Anchors for Global-Slice GP |
| `--coarse-step` | `20` | Coarse grid stride for GP conditioning |
| `--resume` | off | Skip already-completed (field, method, eb) rows |

Output: one CSV per field in `--out-dir`, e.g. `results_QCLOUD.csv`.

## Running on Polaris (Argonne)

Edit the `USER CONFIG` section in `run_polaris.pbs` (data path, binary paths, project allocation), then:

```bash
qsub run_polaris.pbs
```

Build notes for Polaris compressors are in the comments at the bottom of that script.

## Methods

| Name | Description |
|---|---|
| `cross_slice_gp` | GP conditioned on previous decoded slice (inter-slice) |
| `global_slice_gp` | GP conditioned on K RPCholesky anchor points from current slice |
| `qoz_hpez` | QoZ with `-q 4` HPEZ tuning (primary baseline) |
| `sz3` | SZ3 Lorenzo predictor |
| `zfp` | ZFP fixed-accuracy mode |
| `tthresh` | TTHRESH tensor compressor |
