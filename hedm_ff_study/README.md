# Hybrid-QoZ (GP) vs plain QoZ on MIDAS FF-HEDM data

Work done on **kkt** (4×H200), Nov 2026. Data:
`park_ss_ff_270MPa_000510.edf.ge5` — 1441 frames × 2048 × 2048 uint16,
12.09 GB, plus a 10-frame dark.

## Read these first

| file | what |
|---|---|
| `ROBERT_ACTIONS.md` | Robert's 10 suggestions, status + evidence for each |
| `ALL_RESULTS.md` | every compression run, tabulated |
| `TIMINGS.md` | five timing tables incl. full-scan projections |
| `RESULTS.md` | narrative writeup with caveats |
| `slides/hybrid_qoz_hedm.pdf` | 23-slide deck |
| `share/README.md` | standalone GE5 I/O guide (shareable on its own) |

## Headline findings

- **Error bound respected in every run** (77+ compression runs).
- The hybrid helps **only on dark-subtracted data** — on raw frames it trades
  quality for ratio or loses outright; on Miranda it never wins.
- **Dark subtraction dominates**: it lifts *plain* QoZ 121× → 789× at eb=8,
  dwarfing the hybrid's 7–25 %.
- **Decompression**: the hybrid *dominates* at eb ≥ 8 — same bandwidth
  (~149 MiB/s), substantially higher CR. QoZ + file I/O is 86–88 % of
  decompression; the GP is not the cost.
- **Overlapping GP (GPU) with the QoZ subprocess (CPU) gives 3.8×** at 4
  concurrent chunks — 17.1 min → 4.5 min for a full scan.
- **Mixed precision does not help**: 0.84–1.11× (latency-bound), and float32
  Cholesky returns NaN at n=4096.

## Defects found and fixed

1. `QoZ/utils/Config.hpp` missing `<cstdint>`/`<array>` — build fails on
   GCC ≥ 13 with 573 cascading errors. *(branch `fix/gcc13-cstdint-includes`)*
2. No BLAS thread pinning in the GP — 192 threads on 512×512 matrices gave
   **>780 s vs 19.6 s** single-threaded.
3. `rp_cholesky_select` subtracted `dot(gp,gp)` twice — float64 overflow, and
   anchor selection measured **worse than random**. Pinned by
   `tests/test_rp_cholesky.py`.

## Changes to `hybrid_qoz_gp.py`

- RPCholesky fix (3 above)
- `backend={'numpy','jax'}` for `fit_gp_hps` — analytic gradients + GPU,
  **65× on the fit** (337 s → 5.15 s at n_coarse=8192). Gradients verified
  against a complex-step derivative to ~1e-13.
- GP/QoZ timing split in `compress`, four-phase split in `decompress`

## Reproducing

```bash
export OMP_NUM_THREADS=1            # defect 2 — do not skip
export HYBRID_GP_BACKEND=jax        # optional
sbatch scripts/ge5_fixed.sbatch     # main sweep
sbatch scripts/overlap.sbatch       # concurrency scaling
python  scripts/tabulate_all.py     # regenerate tables
python  tests/test_rp_cholesky.py   # regression tests
```

Scripts contain absolute kkt paths (`/storage/vhebbur/github/QoZ/...`) and
assume `QoZ/` + `QoZ-hybrid/` built by `../hybrid_qoz_experiment/patch_qoz_hybrid.sh`.

## Still open

- **Application-specific quality** — blocked on the 270 MPa MIDAS parameter
  file and a metric decision (Hemant/Dishant). *No MIDAS run has happened; this
  study shows the bits survive, not the science.*
- Upper-bound comparison — needs a definition from Sujata.
- Single chunk, single layer: plain CR spans **6×** across chunks (366–2328),
  so one-chunk results are not representative.
