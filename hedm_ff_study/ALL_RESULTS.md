# All results — Hybrid-QoZ (GP) vs plain QoZ

Measured on kkt. Data: `park_ss_ff_270MPa_000510.edf.ge5`, frames 688:752 (64 × 2048 × 2048, 1 GiB) unless noted; dark = `park_ss_ff_270MPa_000510.edf.dark` (10 frames, 1–9 averaged). Miranda = SDRBench `density`, 256 × 384 × 384, float64→float32.

`eb` is an absolute bound in detector counts for HEDM, relative for Miranda. Δ columns are hybrid minus plain.


## HEDM raw — auto — backend `numpy`  
**PRE-FIX (rp_cholesky overflow)**

| eb | CR plain | CR hybrid | ΔCR | PSNR plain | PSNR hybrid | ΔPSNR | tc plain | tc hybrid | bound | verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--:|:--|
| 0.5 | 9.78 | 9.62 | -1.6% | 94.56 | 94.74 | +0.19 | 7.7s | 11.8s | ok | loses |
| 1 | 13.94 | 13.94 | +0.0% | 88.33 | 88.33 | +0.00 | 7.5s | 10.4s | ok | parity |
| 2 | 21.84 | 21.84 | +0.0% | 82.34 | 82.34 | +0.00 | 7.9s | 10.8s | ok | parity |
| 4 | 38.64 | 43.33 | +12.1% | 78.53 | 77.75 | -0.77 | 7.6s | 10.8s | ok | trade |
| 8 | 121.64 | 177.30 | +45.8% | 76.44 | 75.31 | -1.13 | 7.1s | 10.0s | ok | trade |
| 16 | 1086.56 | 748.74 | -31.1% | 73.47 | 74.13 | +0.66 | 6.3s | 9.4s | ok | loses |
| 32 | 2340.62 | 2124.64 | -9.2% | 71.83 | 71.79 | -0.04 | 5.9s | 8.8s | ok | loses |

Bound respected: **7/7**
  ·  n_coarse **256**, anchors **25**, max_step **128**


## HEDM raw — max_step=32 — backend `numpy`  
**PRE-FIX (rp_cholesky overflow)**

| eb | CR plain | CR hybrid | ΔCR | PSNR plain | PSNR hybrid | ΔPSNR | tc plain | tc hybrid | bound | verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--:|:--|
| 0.5 | 9.78 | 9.62 | -1.6% | 94.56 | 94.74 | +0.19 | 7.6s | 328.7s | ok | loses |
| 1 | 13.94 | 13.93 | -0.0% | 88.33 | 88.33 | +0.00 | 7.6s | 356.6s | ok | parity |
| 2 | 21.84 | 21.83 | -0.0% | 82.34 | 82.34 | +0.00 | 7.8s | 337.5s | ok | parity |
| 4 | 38.64 | 43.22 | +11.9% | 78.53 | 77.75 | -0.77 | 8.9s | 300.7s | ok | trade |
| 8 | 121.64 | 174.95 | +43.8% | 76.44 | 75.31 | -1.14 | 7.1s | 323.3s | ok | trade |
| 16 | 1086.56 | 704.05 | -35.2% | 73.47 | 74.07 | +0.60 | 6.3s | 318.5s | ok | loses |
| 32 | 2340.62 | 1553.22 | -33.6% | 71.83 | 71.81 | -0.02 | 9.7s | 343.2s | ok | loses |

Bound respected: **7/7**
  ·  n_coarse **8192**, anchors **819**, max_step **32**


## HEDM raw — auto — backend `numpy`

| eb | CR plain | CR hybrid | ΔCR | PSNR plain | PSNR hybrid | ΔPSNR | tc plain | tc hybrid | bound | verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--:|:--|
| 0.5 | 9.78 | 9.78 | +0.0% | 94.56 | 94.54 | -0.02 | 8.4s | 15.6s | ok | parity |
| 1 | 13.94 | 13.94 | +0.0% | 88.33 | 88.33 | +0.00 | 9.4s | 11.6s | ok | parity |
| 2 | 21.84 | 21.85 | +0.1% | 82.34 | 82.34 | -0.00 | 10.4s | 12.8s | ok | parity |
| 4 | 38.64 | 43.33 | +12.1% | 78.53 | 77.75 | -0.77 | 9.5s | 12.4s | ok | trade |
| 8 | 121.64 | 177.41 | +45.8% | 76.44 | 75.31 | -1.13 | 8.4s | 12.0s | ok | trade |
| 16 | 1086.56 | 917.15 | -15.6% | 73.47 | 73.91 | +0.44 | 7.3s | 12.5s | ok | loses |
| 32 | 2340.62 | 2307.33 | -1.4% | 71.83 | 71.19 | -0.65 | 8.2s | 12.2s | ok | loses |

Bound respected: **7/7**
  ·  n_coarse **256**, anchors **25**, max_step **128**


## HEDM dark — auto — backend `numpy`

| eb | CR plain | CR hybrid | ΔCR | PSNR plain | PSNR hybrid | ΔPSNR | tc plain | tc hybrid | bound | verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--:|:--|
| 0.5 | 10.20 | 10.29 | +1.0% | 94.52 | 94.44 | -0.09 | 8.1s | 11.4s | ok | trade |
| 1 | 15.31 | 15.31 | +0.0% | 88.13 | 88.13 | -0.00 | 8.3s | 10.8s | ok | parity |
| 2 | 24.34 | 24.34 | +0.0% | 82.40 | 82.40 | -0.00 | 9.2s | 11.9s | ok | parity |
| 4 | 76.46 | 81.88 | +7.1% | 78.28 | 78.46 | +0.18 | 7.3s | 10.2s | ok | **win both** |
| 8 | 789.02 | 1208.96 | +53.2% | 77.37 | 78.28 | +0.91 | 8.6s | 12.7s | ok | **win both** |
| 16 | 1593.77 | 1725.98 | +8.3% | 77.08 | 78.07 | +0.99 | 8.7s | 12.0s | ok | **win both** |
| 32 | 2698.60 | 2894.14 | +7.2% | 76.35 | 77.73 | +1.37 | 6.6s | 9.1s | ok | **win both** |

Bound respected: **7/7**
  ·  n_coarse **256**, anchors **25**, max_step **128**


## HEDM dark — max_step=32 — backend `numpy`

| eb | CR plain | CR hybrid | ΔCR | PSNR plain | PSNR hybrid | ΔPSNR | tc plain | tc hybrid | bound | verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--:|:--|
| 0.5 | 10.20 | 10.40 | +2.0% | 94.52 | 94.21 | -0.32 | 8.2s | 239.0s | ok | trade |
| 1 | 15.31 | 15.31 | -0.0% | 88.13 | 88.13 | +0.00 | 8.2s | 423.1s | ok | parity |
| 2 | 24.34 | 24.34 | -0.0% | 82.40 | 82.39 | -0.00 | 10.2s | 283.7s | ok | parity |
| 4 | 76.46 | 83.66 | +9.4% | 78.28 | 78.57 | +0.29 | 8.8s | 295.1s | ok | **win both** |
| 8 | 789.02 | 1171.48 | +48.5% | 77.37 | 78.47 | +1.10 | 8.8s | 238.9s | ok | **win both** |
| 16 | 1593.77 | 1786.87 | +12.1% | 77.08 | 78.66 | +1.58 | 6.6s | 183.5s | ok | **win both** |
| 32 | 2698.60 | 2626.42 | -2.7% | 76.35 | 77.86 | +1.51 | 8.6s | 272.2s | ok | loses |

Bound respected: **7/7**
  ·  n_coarse **8192**, anchors **819**, max_step **32**


## HEDM dark — auto — backend `jax`

| eb | CR plain | CR hybrid | ΔCR | PSNR plain | PSNR hybrid | ΔPSNR | tc plain | tc hybrid | bound | verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--:|:--|
| 0.5 | 10.20 | 10.29 | +1.0% | 94.52 | 94.44 | -0.09 | 12.7s | 15.4s | ok | trade |
| 1 | 15.31 | 15.31 | +0.0% | 88.13 | 88.13 | -0.00 | 8.2s | 10.4s | ok | parity |
| 2 | 24.34 | 24.34 | +0.0% | 82.40 | 82.40 | -0.00 | 7.8s | 9.7s | ok | parity |
| 4 | 76.46 | 81.89 | +7.1% | 78.28 | 78.46 | +0.18 | 8.2s | 9.6s | ok | **win both** |
| 8 | 789.02 | 1208.95 | +53.2% | 77.37 | 78.28 | +0.91 | 6.8s | 12.9s | ok | **win both** |
| 16 | 1593.77 | 1725.98 | +8.3% | 77.08 | 78.07 | +0.99 | 6.6s | 9.6s | ok | **win both** |
| 32 | 2698.60 | 2894.21 | +7.2% | 76.35 | 77.73 | +1.37 | 6.5s | 8.7s | ok | **win both** |

Bound respected: **7/7**
  ·  n_coarse **256**, anchors **25**, max_step **128**


## HEDM dark — max_step=32 — backend `jax`  
**timings contended from eb=4**

| eb | CR plain | CR hybrid | ΔCR | PSNR plain | PSNR hybrid | ΔPSNR | tc plain | tc hybrid | bound | verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--:|:--|
| 0.5 | 10.20 | 10.19 | -0.0% | 94.52 | 94.52 | -0.00 | 9.7s | 57.8s | ok | parity |
| 1 | 15.31 | 15.30 | -0.0% | 88.13 | 88.13 | +0.00 | 8.4s | 53.0s | ok | parity |
| 2 | 24.34 | 24.32 | -0.1% | 82.40 | 82.40 | -0.00 | 7.7s | 57.3s | ok | parity |
| 4 | 76.46 | 85.69 | +12.1% | 78.28 | 78.59 | +0.30 | 11.3s | 53.4s | ok | **win both** |
| 8 | 789.02 | 1184.43 | +50.1% | 77.37 | 78.65 | +1.28 | 7.1s | 107.6s | ok | **win both** |
| 16 | 1593.77 | 1712.47 | +7.4% | 77.08 | 78.21 | +1.13 | 6.5s | 55.4s | ok | **win both** |
| 32 | 2698.60 | 2624.12 | -2.8% | 76.35 | 78.07 | +1.72 | 6.4s | 52.1s | ok | loses |

Bound respected: **7/7**
  ·  n_coarse **8192**, anchors **819**, max_step **32**


## Miranda — auto — backend `numpy`  
**relative bounds**

| eb | CR plain | CR hybrid | ΔCR | PSNR plain | PSNR hybrid | ΔPSNR | tc plain | tc hybrid | bound | verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--:|:--|
| 1e-04 | 44.75 | 45.97 | +2.7% | 92.05 | 90.21 | -1.84 | 1.6s | 2.7s | ok | trade |
| 5e-04 | 104.00 | 93.69 | -9.9% | 79.37 | 77.97 | -1.40 | 1.0s | 1.7s | ok | loses |
| 1e-03 | 153.88 | 158.31 | +2.9% | 75.10 | 73.54 | -1.55 | 1.0s | 2.1s | ok | trade |
| 5e-03 | 449.15 | 427.46 | -4.8% | 64.41 | 62.89 | -1.52 | 0.9s | 1.9s | ok | loses |
| 1e-02 | 702.91 | 686.54 | -2.3% | 59.34 | 56.83 | -2.51 | 0.9s | 1.9s | ok | loses |

Bound respected: **5/5**
  ·  n_coarse **144**, anchors **14**, max_step **64**


## Chunk-size scaling (HEDM dark, auto max_step, eb = 1 count)

| frames | MiB | tc plain | tc hybrid | overhead | n_coarse |
|---:|---:|---:|---:|---:|---:|
| 16 | 256 | 2.15s | 3.76s | 1.8× | 256 |
| 32 | 512 | 4.03s | 6.30s | 1.6× | 256 |
| 64 | 1024 | 7.91s | 12.75s | 1.6× | 256 |
| 128 | 2048 | 17.93s | 474.50s | 26.5× | 2048 |
| 180 | 2880 | 26.24s | 42.69s | 1.6× | 512 |

`_effective_max_step` is non-monotonic: 16–96 frames → 256 coarse points, **128 frames → 2048**, 160–256 → 512.


## GP acceleration (n_coarse = 8192, max_step = 32)

| stage | numpy | jax | speedup |
|---|---:|---:|---:|
| hyperparameter fit | 337.4 s | **5.15 s** | **65×** |
| objective calls | 1145 | 140 | 8.2× fewer |
| per objective call | 294.6 ms | 23.6 ms | 12.5× |
| rp_cholesky_select | 1.26 s | 1.26 s | (numpy) |
| predict L0 (7,373) | 0.32 s | 0.32 s | (numpy) |
| predict L1 (57,344) | 2.47 s | 2.47 s | (numpy) |

Measured GP total ≈ **9.2 s**, but end-to-end reports GP ≈ 45 s — the ~35 s difference is full-volume array handling inside `compress`, not GP mathematics. **Not yet directly measured.**

Per-NLL-evaluation micro-benchmark (H200, float64):

| n | CPU | GPU | speedup |
|---:|---:|---:|---:|
| 144 | 1.36 ms | 0.44 ms | 3.1× |
| 256 | 4.98 ms | 0.46 ms | 10.8× |
| 512 | 27.90 ms | 0.57 ms | 48.9× |
| 1024 | 79.20 ms | 0.80 ms | 99.0× |
| 2000 | 371.50 ms | 1.72 ms | 216.0× |

## Defects found and fixed

| # | Defect | Effect | Status |
|---|---|---|---|
| 1 | `Config.hpp` missing `<cstdint>`/`<array>` | build fails on GCC ≥ 13, 573 cascading errors | fixed, pushed to `fix/gcc13-cstdint-includes` |
| 2 | no BLAS thread pinning in the GP | 192 threads on 512×512: **>780 s vs 19.6 s** | fixed (`QOZ_NUM_THREADS`) |
| 3 | `rp_cholesky_select` subtracts `dot(gp,gp)` twice | float64 overflow; anchor choice **worse than random** | fixed, 4 regression tests |
| 4 | JAX kernel used wrong coord convention (mine) | fitted a different kernel; HPs off 60% | fixed before merge |

## Caveats

- One chunk, one layer, one sample. No error bars.
- Gains confined to 4–32 counts; at 0.5–2 counts (plausible peak-finding regime) hybrid and plain are indistinguishable.
- **No MIDAS validation** — grain recovery untested. The study's actual question is still open.
- `jax_dark_ms32` wall times from eb=4 onward are inflated by a concurrent profiling job; CR/PSNR unaffected.
- numpy vs jax are **not bit-equivalent** at `max_step=32` (CR differs up to 4.2%); the backend must be pinned between compress and decompress.

