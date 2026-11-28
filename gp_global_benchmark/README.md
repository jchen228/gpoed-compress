# Global GP 2D Benchmark

Gaussian Process compression benchmark for atmospheric simulation data, comparing
a global GP predictor against the QoZ 2D baseline across three ISABEL hurricane fields.

## Algorithm

Each 2D slice (500×500) is split into anchor and test points.
Anchors are selected via **Randomly-Pivoted Cholesky** (RPCholesky) on a
**Squared-Exponential (SE) kernel** with length-scale `ℓ` and signal variance `σ²`
fitted by MLE on a 500-point subsample.  The adaptive anchor count is
`k = ceil((500/ℓ)²)`, clamped to [50, 5000].

The GP predicts all non-anchor test points from the anchors using the posterior mean.
Three **mean function** variants are benchmarked on every field:

| Variant | Description | Overhead |
|---------|-------------|----------|
| `const` | Slice mean (standard GP) | 0 B/slice |
| `poly`  | Degree-2 polynomial fit m(y,x) | 48 B/slice (6×float64) |
| `block` | 50×50 block averages, bilinearly interpolated | 400 B/slice (100×float32) |

For `poly` and `block`, the GP is applied to detrended values and the mean is added
back after prediction.

**Encoding:**
- **Dense fields (U, W):** anchor values via `sz_quantize_encode`; residuals via QoZ 2D subprocess.
- **Sparse fields (QCLOUD):** both anchors and residuals via `sz_quantize_encode`
  (QoZ's LinearQuantizer + Huffman + zstd, called through a compiled C++ shared library).
  QCLOUD is transformed to log-space (`log(x + 1e-5)`) before processing.

## Experiment Setup

- **Dataset:** ISABEL hurricane simulation, 100×500×500 float32
  - `U` — horizontal wind (smooth, `ℓ ≈ 47 px`)
  - `W` — vertical wind (turbulent, `ℓ ≈ 3 px`)
  - `QCLOUD` — cloud water mixing ratio (sparse: 99.2% at floor, `ℓ ≈ 2 px`, log-space)
- **Error bounds (ABS):** 1×10⁻², 1×10⁻³, 1×10⁻⁴ (relative to data range)
- **Slices evaluated:** z = 45–54 (10 slices)
- **Baseline:** QoZ 2D (`-q 4`, ABS mode) run per-slice via subprocess

## Results

### U (smooth)

| EB   | Method | CR     | PSNR (dB) | Δ vs QoZ |
|------|--------|--------|-----------|----------|
| 1e-2 | QoZ    | 103.6× | 53.10     | baseline |
| 1e-2 | const  | 101.8× | 53.73     | +0.62 dB |
| 1e-2 | poly   | 101.2× | 53.58     | +0.48 dB |
| 1e-3 | QoZ    |  26.6× | 68.43     | baseline |
| 1e-3 | const  |  24.9× | 68.63     | +0.20 dB |
| 1e-3 | block  |  24.3× | 68.76     | +0.33 dB |
| 1e-4 | QoZ    |   9.0× | 84.96     | baseline |
| 1e-4 | const  |   8.6× | 84.90     | −0.06 dB |

All mean variants perform similarly on U; the GP matches QoZ within ~0.3 dB.

### W (turbulent)

| EB   | Method | CR     | PSNR (dB) | Δ vs QoZ |
|------|--------|--------|-----------|----------|
| 1e-2 | QoZ    |  57.3× | 50.70     | baseline |
| 1e-2 | const  |  56.1× | 50.82     | +0.11 dB |
| 1e-3 | QoZ    |  13.9× | 65.19     | baseline |
| 1e-3 | const  |  13.8× | 65.19     | ≈0.00 dB |
| 1e-4 | QoZ    |   5.8× | 84.79     | baseline |
| 1e-4 | const  |   5.7× | 84.79     | ≈0.00 dB |

W is dominated by fine-scale turbulence (`ℓ ≈ 3 px`); GP matches QoZ exactly
at tighter EBs with no benefit from spatially-varying mean.

### QCLOUD (sparse, log-space)

| EB   | Method | CR     | PSNR (dB) | Δ vs QoZ  |
|------|--------|--------|-----------|-----------|
| 1e-2 | QoZ    |  394×  | 65.12     | baseline  |
| 1e-2 | const  |  785×  | 57.13     | −8.0 dB   |
| 1e-2 | poly   |  759×  | 61.53     | −3.6 dB   |
| 1e-3 | QoZ    |  154×  | 82.75     | baseline  |
| 1e-3 | **poly**| **198×**| 68.64   | −14.1 dB  |
| 1e-3 | block  |  130×  | 70.19     | −12.6 dB  |
| 1e-3 | const  |   96×  | 63.84     | −18.9 dB  |
| 1e-4 | QoZ    |   83×  | 101.10    | baseline  |
| 1e-4 | const  |   53×  | 89.80     | −11.3 dB  |

For QCLOUD, the GP with polynomial mean achieves **198× CR at 1e-3 — exceeding QoZ
(154×)** in compression ratio, though with a −14 dB PSNR penalty. The small
length-scale (`ℓ ≈ 2 px`) limits prediction quality; the PSNR gap vs QoZ reflects
QoZ's ability to exploit the near-zero structure of cloud water directly.

## Usage

### Build the entropy library

```bash
# Linux (HPC):
g++ -O3 -shared -fPIC -std=c++17 -o sz_entropy.so sz_entropy.cpp

# macOS:
g++ -O3 -dynamiclib -std=c++17 -o sz_entropy.dylib sz_entropy.cpp
```

### Run locally

```bash
pip install -r requirements.txt

python benchmark_2d_gp_global.py \
    --qoz_bin  /path/to/qoz \
    --data_dir /path/to/100x500x500 \
    --cache_dir ./hp_cache
```

### Run on Polaris (PBS)

Edit `run_benchmark.sh` to set `YOUR_PROJECT_HERE`, `YOUR_ENV_HERE`, and data paths,
then:

```bash
qsub run_benchmark.sh
```

## Files

| File | Description |
|------|-------------|
| `benchmark_2d_gp_global.py` | Main benchmark script (v17) |
| `anchor_select.py` | RPCholesky anchor selection (CUDA-tuned for A100) |
| `gp_predict.py` | GP posterior mean prediction via GPU matmul |
| `sz_entropy.py` | Python ctypes wrapper for the entropy codec |
| `sz_entropy.cpp` | C++ source for QoZ Huffman+zstd codec (compile before use) |
| `requirements.txt` | Python dependencies |
| `run_benchmark.sh` | PBS job script for Argonne Polaris |
