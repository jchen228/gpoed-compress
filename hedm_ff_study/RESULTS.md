# Hybrid-QoZ (GP) vs plain QoZ on FF-HEDM detector data

**Status: preliminary.** One 64-frame chunk of one layer. No MIDAS validation yet.
Prepared on kkt, 2026-11-19.

Data: `park_ss_ff_270MPa_000510.edf.ge5` — 1441 frames of 2048×2048 uint16,
8192-byte header (verified: 8192 is the only header size for which
`(filesize − header) % (2048·2048·2) == 0`). Chunk used: frames 688:752
(64 × 2048 × 2048, 1 GiB as float32).
Dark: `park_ss_ff_270MPa_000510.edf.dark` — 10 frames, same header convention;
frames 1–9 averaged (frame 0 is an outlier, mean 1852 vs 1890).

---

## 1. Headline

On **dark-subtracted** frames the GP hybrid gives a **consistent ~7–8 % compression
gain at loose error bounds, at equal or better reconstruction quality**, and is
**neutral (±0 %) at the tight bounds** that peak-finding would actually use.

Two things must be said alongside that, or the result is misleading:

- **Dark subtraction is by far the dominant effect.** It takes *plain* QoZ from
  121× to 789× at an 8-count bound — a 6.5× improvement from a preprocessing
  step, dwarfing the hybrid's 7–8 %. The hybrid's gain is a second-order effect
  on top of it.
- **The +53 % point at eb = 8 is an outlier, not the headline.** Its neighbours
  are +7 % and +8 %. A non-monotonic spike at a single bound is most likely a
  quantisation-threshold artifact in plain QoZ, not a property of the method.
  It needs explaining before it is quoted.

## 2. Correctness

**The error bound was respected in every run** — 28/28 across both arms, raw and
dark-subtracted, at all seven bounds. Max error equals the requested bound
exactly, as an ABS-mode quantiser should behave. This is the one claim here that
is solid and unqualified.

## 3. Results

Chunk 688:752, absolute bounds in detector counts. `Δ` is hybrid vs plain CR.

> **"eb % of range"** is the bound expressed as a fraction of the chunk's full
> data range (15049 counts raw, 14722 dark-subtracted) — i.e. the `eb_rel` the
> Python API consumes. It is included for comparability with relative-bound
> studies, but it is the *less* informative number here: the range is set by a
> few bright Bragg peaks, so a percentage of it says nothing about the
> background. 32 counts is only 0.22 % of the range yet **6× the entire noise
> floor** (σ≈5 after dark subtraction), and the noise floor is what governs
> peak detection.

### Raw frames (auto `max_step`, n_coarse = 256, 25 anchors)

| eb (counts) | eb % of range | CR plain | CR hybrid | Δ | PSNR plain | PSNR hybrid |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.0033 % | 9.78 | 9.78 | +0.0 % | 94.56 | 94.54 |
| 1 | 0.0066 % | 13.94 | 13.94 | +0.0 % | 88.33 | 88.33 |
| 2 | 0.0133 % | 21.84 | 21.85 | +0.0 % | 82.34 | 82.34 |
| 4 | 0.0266 % | 38.64 | 43.33 | +12.1 % | 78.53 | 77.75 |
| 8 | 0.0532 % | 121.64 | 177.41 | +45.9 % | 76.44 | 75.31 |
| 16 | 0.1063 % | 1086.56 | 917.15 | −15.6 % | 73.47 | 73.91 |
| 32 | 0.2126 % | 2340.62 | 2307.33 | −1.4 % | 71.83 | 71.19 |

Note the gains at 4 and 8 come with **lower** PSNR — those are rate–distortion
trades, not wins.

### Dark-subtracted (auto `max_step`)

| eb (counts) | eb % of range | CR plain | CR hybrid | Δ | PSNR plain | PSNR hybrid |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.0034 % | 10.20 | 10.29 | +0.9 % | 94.52 | 94.44 |
| 1 | 0.0068 % | 15.31 | 15.31 | +0.0 % | 88.13 | 88.13 |
| 2 | 0.0136 % | 24.34 | 24.34 | +0.0 % | 82.40 | 82.40 |
| 4 | 0.0272 % | 76.46 | 81.88 | +7.1 % | 78.28 | **78.46** |
| 8 | 0.0543 % | 789.02 | 1208.96 | +53.2 % | 77.37 | **78.28** |
| 16 | 0.1087 % | 1593.77 | 1725.98 | +8.3 % | 77.08 | **78.07** |
| 32 | 0.2174 % | 2698.60 | 2894.14 | +7.2 % | 76.35 | **77.73** |

Here the hybrid wins on **both** axes at 4/8/16/32 — higher CR *and* higher PSNR.
These are genuine Pareto improvements, so the rate–distortion objection does not
apply.

### Dark-subtracted, `max_step = 32`

The README recommends this setting. It is **not worth it**. It does buy a small
genuine edge at mid bounds (+12.1 % vs +8.3 % at eb = 16) but costs
**~180–420 s per 1 GiB chunk against ~10–13 s for auto — a 20–40× penalty** —
and it is *worse* than auto at eb = 32 (−2.7 % vs +7.2 %).

| eb | eb % of range | CR plain | CR hybrid | Δ | PSNR plain | PSNR hybrid | tc hybrid |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.0034 % | 10.20 | 10.40 | +2.0 % | 94.52 | 94.21 | 239 s |
| 1 | 0.0068 % | 15.31 | 15.31 | −0.0 % | 88.13 | 88.13 | 423 s |
| 2 | 0.0136 % | 24.34 | 24.34 | −0.0 % | 82.40 | 82.39 | 284 s |
| 4 | 0.0272 % | 76.46 | 83.66 | +9.4 % | 78.28 | **78.57** | 295 s |
| 8 | 0.0543 % | 789.02 | 1171.48 | +48.5 % | 77.37 | **78.47** | 239 s |
| 16 | 0.1087 % | 1593.77 | 1786.87 | +12.1 % | 77.08 | **78.66** | 183 s |
| 32 | 0.2174 % | 2698.60 | 2626.42 | −2.7 % | 76.35 | **77.86** | 272 s |

**Recommendation: use auto `max_step`.** 8192 coarse points with 819 anchors
does not justify 20–40× the compute over 256/25.

### Summary: when does the hybrid actually win?

Classifying each run — *win both* = higher CR **and** higher PSNR;
*trade* = higher CR but lower PSNR; *parity* = within ±0.5 % CR.

| arm | 0.5 | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| raw, auto | parity | parity | parity | trade | trade | **loses** | **loses** |
| dark, auto | trade | parity | parity | **win both** | **win both** | **win both** | **win both** |
| dark, ms32 | trade | parity | parity | **win both** | **win both** | **win both** | **loses** |

This is the clearest statement of the result: **the hybrid only helps on
dark-subtracted data.** On raw frames it either trades quality for ratio or
loses outright. Dark subtraction is a precondition for the method, not an
optional preprocessing choice.

## 4. Defects found and fixed

All three are in upstream/collaborator code, independent of the science result,
and worth upstreaming regardless of how the comparison turns out.

| # | Defect | Effect | Fix |
|---|---|---|---|
| 1 | `QoZ/utils/Config.hpp` uses `uint8_t`/`std::array` without `<cstdint>`/`<array>` | Build fails on GCC ≥ 13 with 573 cascading errors far from the cause | Two includes, folded into `patch_qoz_hybrid.sh` (branch `fix/gcc13-cstdint-includes`, pushed) |
| 2 | No BLAS thread pinning in the GP path | 192 threads on 512×512 matrices: **>780 s vs 19.6 s single-threaded, >40× slowdown** | Pin threads before importing numpy (`QOZ_NUM_THREADS`) |
| 3 | `rp_cholesky_select` subtracts `dot(gp,gp)` twice | float64 overflow; residual collapses; pivot sampling degenerates to uniform — anchor selection measured **worse than random** | Scale by the Schur diagonal at the pivot, `g[idx]` |

Defect 3 is the significant one scientifically: before the fix the GP was being
conditioned on an anchor set no better than noise. Pinned by
`tests/test_rp_cholesky.py` (4 tests; verified to fail on the old code).

## 5. Figures

| File | Shows |
|---|---|
| `plots/ge5_rate_distortion.png` | CR vs PSNR — the like-for-like comparison; **lead with this** |
| `plots/ge5_delta.png` | Hybrid's % CR advantage vs bound, per arm |
| `plots/ge5_cr.png` | CR vs error bound |
| `plots/ge5_time.png` | Wall time (shows the `max_step=32` penalty) |

## 6. Limitations

- **One chunk, one layer, one sample.** No error bars, no cross-layer variation.
- **The gains are all at loose bounds.** At 0.5–2 counts, the regime plausibly
  needed for reliable peak-finding, hybrid and plain are indistinguishable.
  Whether 4–32 counts is scientifically acceptable is exactly what MIDAS has to
  decide, and it has not been asked yet.
- **No MIDAS validation.** Nothing here shows grains are recovered correctly.
  The study's actual question — same grain count, orientation, position, strain —
  remains open pending the parameter file for this 270 MPa layer.
- **Raw vs dark-subtracted is a real methodological choice**, not a detail. The
  README's plan ("keep MIDAS untouched, swap only the frames") implies compressing
  raw. Compressing dark-subtracted data is a different pipeline and would need
  MIDAS's dark handling adjusted accordingly.

## 7. Reproducing

```bash
sbatch scripts/ge5_fixed.sbatch           # the sweep (3 arms, ~1 h)
python scripts/plot_ge5.py                # figures
python tests/test_rp_cholesky.py          # the anchor-selection regression tests
```
Always run with `OMP_NUM_THREADS=1` (defect 2).
