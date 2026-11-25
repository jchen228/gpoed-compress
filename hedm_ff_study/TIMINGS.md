# Total timings

All runs on kkt, 8 CPU cores, `OMP_NUM_THREADS=1`, 1×H200 where JAX is used. HEDM = 64×2048×2048 chunk (1024 MiB); Miranda = 256×384×384 (151 MiB). Each run sweeps 7 error bounds (Miranda 5).


## 1. Total time per sweep (all bounds summed)

| dataset | arm | backend | runs | plain C | plain D | plain **total** | hybrid C | hybrid D | hybrid **total** | overhead |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HEDM raw | auto | numpy | 7 | 61.7s | 38.9s | **100.5s** | 89.1s | 54.7s | **143.7s** | 1.4× |
| HEDM dark | auto | numpy | 7 | 56.8s | 37.1s | **93.9s** | 78.2s | 46.4s | **124.6s** | 1.3× |
| HEDM dark | max_step=32 | numpy | 7 | 59.3s | 40.8s | **100.1s** | 1935.5s | 365.3s | **2300.8s** | 23.0× |
| HEDM dark | auto | jax | 7 | 56.8s | 40.5s | **97.2s** | 76.2s | 43.6s | **119.8s** | 1.2× |
| HEDM dark | max_step=32 | jax *(contended)* | 7 | 57.1s | 41.9s | **99.0s** | 436.6s | 376.2s | **812.8s** | 8.2× |
| HEDM raw | auto | numpy (pre-fix) | 7 | 50.0s | 28.4s | **78.3s** | 72.0s | 41.6s | **113.6s** | 1.4× |
| HEDM raw | max_step=32 | numpy (pre-fix) | 7 | 55.1s | 29.0s | **84.1s** | 2308.5s | 320.8s | **2629.3s** | 31.3× |
| Miranda | auto | numpy | 5 | 5.3s | 3.0s | **8.3s** | 10.3s | 4.3s | **14.6s** | 1.8× |

## 2. Normalised: seconds per GiB (median over bounds)

| dataset | arm | backend | plain C | plain D | hybrid C | hybrid D |
|---|---|---|---:|---:|---:|---:|
| HEDM raw | auto | numpy | 8.44 | 5.43 | 12.38 | 7.38 |
| HEDM dark | auto | numpy | 8.30 | 4.97 | 11.44 | 6.53 |
| HEDM dark | max_step=32 | numpy | 8.56 | 5.76 | 272.18 | 51.29 |
| HEDM dark | auto | jax | 7.77 | 5.27 | 9.71 | 6.02 |
| HEDM dark | max_step=32 | jax *(contended)* | 7.69 | 6.25 | 55.39 | 47.52 |
| HEDM raw | auto | numpy (pre-fix) | 7.49 | 3.93 | 10.43 | 5.66 |
| HEDM raw | max_step=32 | numpy (pre-fix) | 7.60 | 3.85 | 328.66 | 45.52 |
| Miranda | auto | numpy | 6.47 | 3.97 | 13.20 | 5.49 |

## 3. Total time per run (compress + decompress), by error bound

HEDM bounds in detector counts; Miranda relative.

| run | eb=0.5 | eb=1 | eb=2 | eb=4 | eb=8 | eb=16 | eb=32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| HEDM raw auto `numpy` | 26s | 20s | 21s | 18s | 19s | 20s | 19s |
| HEDM dark auto `numpy` | 19s | 19s | 18s | 17s | 19s | 18s | 14s |
| HEDM dark max_step=32 `numpy` | 291s | 480s | 332s | 354s | 289s | 235s | 319s |
| HEDM dark auto `jax` | 23s | 18s | 16s | 15s | 19s | 15s | 14s |
| HEDM dark max_step=32 `jax` *(contended)* | 105s | 101s | 105s | 101s | 202s | 101s | 98s |
| HEDM raw auto `numpy (pre-fix)` | 20s | 17s | 18s | 16s | 15s | 14s | 14s |
| HEDM raw max_step=32 `numpy (pre-fix)` | 376s | 402s | 384s | 346s | 368s | 365s | 388s |

*(hybrid only; plain is 11–16 s total at every HEDM bound)*

## 4. Chunk-size scaling — total time (eb = 1 count)

| frames | MiB | plain total | hybrid total | overhead | hybrid s/GiB | n_coarse |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 256 | 3.4s | 5.7s | 1.7× | 22.7 | 256 |
| 32 | 512 | 6.7s | 10.3s | 1.5× | 20.5 | 256 |
| 64 | 1024 | 13.3s | 20.7s | 1.6× | 20.7 | 256 |
| 128 | 2048 | 28.7s | 491.7s | 17.1× | 245.8 | 2048 |
| 180 | 2880 | 41.3s | 71.3s | 1.7× | 25.4 | 512 |

## 5. Full-scan projection (1441 frames = 22.5 chunks of 64)

| configuration | per chunk | **full scan** |
|---|---:|---:|
| hybrid, auto, `numpy` | 18.5s | **6.9 min** |
| hybrid, max_step=32, `numpy` | 319.3s | **119.8 min** |
| hybrid, auto, `jax` | 16.1s | **6.1 min** |
| hybrid, max_step=32, `jax` *(contended)* | 101.4s | **38.1 min** |
| plain QoZ (reference) | 13.6s | **5.1 min** |

**Caveat:** `jax max_step=32` wall times are inflated by a concurrent profiling job from eb=4 onward and should not be quoted; a clean re-run is pending. CR and PSNR are unaffected.

