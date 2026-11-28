# GP Tile Compression

Tile-based Gaussian process prediction for scientific field compression, benchmarked against [QoZ](https://github.com/szcompressor/QoZ) on Hurricane Isabel simulation data.

## Algorithm

Each 500×500 slice is divided into a 10×10 grid of 50×50 tiles. For every tile:

1. **Hyperparameter estimation** — fit an anisotropic squared-exponential kernel `k(p,q) = σ² exp(−Δy²/2ℓ_y² − Δx²/2ℓ_x²)` using Kronecker-structured MLE on all 2500 tile points. HPs are refit every 10 slices and cached.

2. **Anchor selection** — choose *k* anchor points via Randomly-Pivoted Cholesky (RPCholesky) + GKS column-subset selection, using the fitted anisotropic kernel. *k* varies by error bound for smooth/turbulent fields (100 / 200 / 400 at EB 1e-2 / 1e-3 / 1e-4); fixed at 100 for sparse fields.

3. **GP prediction** — compute the GP posterior mean at all non-anchor points conditioned on the anchor values, using GPU-accelerated kernel evaluation (MPS on Apple Silicon, CUDA on HPC, CPU fallback).

4. **Encoding** — anchor values and GP residuals are independently compressed with QoZ's `LinearQuantizer + HuffmanEncoder + zstd` pipeline (compiled C++, exposed via ctypes in `sz_entropy`).

Hyperparameter storage (12 bytes/tile/refit) is counted in the compressed total.

## Setup

**Dependencies:** Python ≥ 3.9, numpy, scipy, torch (optional, for GPU). See `requirements.txt`.

**Encoder library** — build `sz_entropy.dylib` / `.so` from the included C++ source:

```bash
cd batch_gp_pred
QOZ_SRC=/path/to/QoZ ./build_sz_entropy.sh
```

Requires the [QoZ](https://github.com/szcompressor/QoZ) source tree (headers only, no build needed) and `libzstd`.

**QoZ binary** — the baseline comparison uses the `qoz` binary. Build QoZ normally and set `QOZ_BIN` in `benchmark_2d_gp_adapt.py`.

**Data** — Hurricane Isabel dataset (100×500×500 float32 `.dat` files for fields U, W, QCLOUD). Set `DATA_DIR` in the benchmark script.

## Results

Benchmark: 10 slices (z = 45–55) of the Hurricane Isabel dataset. Compression ratio = uncompressed bytes / compressed bytes. Baseline is QoZ `-q 4` slice-by-slice.

| Field | EB (rel) | QoZ CR | GP-tile CR | GP / QoZ |
|-------|----------|--------|------------|----------|
| U (smooth) | 1e-2 | 103.6× | 39.2× | 38% |
| U (smooth) | 1e-3 | 26.6× | 8.75× | 33% |
| U (smooth) | 1e-4 | 9.0× | 2.46× | 27% |
| W (turbulent) | 1e-2 | 57.3× | 32.8× | 57% |
| W (turbulent) | 1e-3 | 13.9× | 7.43× | 53% |
| W (turbulent) | 1e-4 | 5.8× | 2.66× | 46% |
| QCLOUD (sparse) | 1e-2 | 394× | 80.0× | 20% |
| QCLOUD (sparse) | 1e-3 | 154× | 53.8× | 35% |
| QCLOUD (sparse) | 1e-4 | 82.9× | 30.2× | 36% |

The GP method consistently trails QoZ. The bottleneck is correlation scale: turbulent (W) and sparse (QCLOUD) fields have correlation lengths of 1–3 px, while anchor spacing at k=100 on a 50×50 tile is ~5 px. QoZ's Lorenzo predictor exploits immediate pixel neighbors and cannot be matched by tile-level GP interpolation at this resolution.

## Repository Structure

```
benchmark_2d_gp_adapt.py   main benchmark script
batch_gp_pred/
  anchor_select.py          RPCholesky + GKS anchor selection (anisotropic + Gibbs kernels)
  gp_predict.py             GP posterior mean (MPS/CUDA/CPU)
  rpgks.py                  GKS column-subset selection on the RP Cholesky factor
  sz_entropy.py             ctypes wrapper for the compiled encoder
  sz_entropy.cpp            C++ encoder (QoZ LinearQuantizer + Huffman + zstd)
  build_sz_entropy.sh       build script for the shared library
requirements.txt
```
