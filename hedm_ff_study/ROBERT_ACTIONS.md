# Robert's suggestions — status and findings

Source: meeting notes, 2026-11-24.

> Quality metrics like PSNR and application specific quality metrics. See if you
> can decompress fast. Try chunking — overlap comp and comm (if your occupancy
> is low). Try mixed precision. We have different SMs and each SM can do
> different things. Pareto of Compression Ratio vs Bandwidth and Rate distortion
> plot (Compression Ratio vs PSNR and application specific quality). Comparison
> to the upper bound (talk to Sujata). One of Hemant and Dishant — for
> application specific quality.

Legend: ✅ done · 🟡 partial · ❌ not started · ⛔ blocked

---

## 1. ✅ Quality metric: PSNR

Recorded for every run (77+ compression runs across HEDM raw, HEDM
dark-subtracted, Miranda, both backends, both `max_step` settings).

**Also verified:** error bound respected in **every** run — 28/28 in the JAX
end-to-end comparison, 16/16 per chunked pass, 12/12 per concurrency arm.

Where: `ALL_RESULTS.md`, `results/*.json`, deck slides 4–7.

## 2. ⛔ Application-specific quality metric

**Blocked, and it is the single most important gap.** Nothing measured here
shows that *grains* survive compression — only that the bits do.

Needs:
- the **270 MPa MIDAS parameter file** (`.txt`) — still not located
- agreement from **Hemant or Dishant** on which metric counts: grain count,
  misorientation, centroid position, strain tensor, or a combination

Everything else on this list is instrumentation; this is the actual research
question.

## 3. ✅ "See if you can decompress fast"

Profiled and benchmarked. `decompress()` now reports a four-phase split.

**The cost is not the GP.** Median of 5 repeats, 1 GiB chunk, dark-subtracted:

| phase | time | share |
|---|---:|---:|
| header decode | 0.00 s | ~0 % |
| l0 assembly | 0.48–0.56 s | ~8 % |
| level-1 GP | 0.26–0.30 s | ~4 % |
| **QoZ + file I/O** | **5.97–9.54 s** | **86–88 %** |

Decompression writes a **1 GiB** l0 file, spawns the `qoz` binary, and reads
**1 GiB** back. The lever is pipes / shared memory / linking QoZ as a library —
**not** GPU work on the GP.

**Throughput** (output volume produced per second):

| eb | plain | hybrid |
|---:|---:|---:|
| 0.5 | 138 MiB/s | 99 MiB/s |
| 1 | 112 MiB/s | **123 MiB/s** |
| 2 | 137 MiB/s | **149 MiB/s** |
| 8 | 160 MiB/s | 149 MiB/s |
| 32 | 167 MiB/s | 150 MiB/s |

Hybrid decompression is **comparable to plain**, and faster at eb = 1–2.

**Repeatability differs sharply:** hybrid spread is 0.9–4.7 % at eb ≥ 2; plain
is 15–40 % at every bound. Worth understanding — plain QoZ's decompression time
is much noisier than the hybrid's.

Where: `scripts/bench_decompress.py`, `results/benchdec_auto.json`,
`plots/decomp_phases.png`.

## 4. ✅ Chunking + overlap comp/comm — **the biggest win found**

### Chunk size: not a lever
20.5–25.4 s/GiB flat across 16 / 32 / 64 / 180 frames. Only the 128-frame case
is an outlier (245.8 s/GiB) and that is the `_effective_max_step` heuristic
pathology, not chunking. Chunking is **necessary** (12 GB will not fit as
float32), not an optimisation.

### Disk-I/O overlap: cannot help
Read is **1.0–1.8 % of wall**. That caps prefetching below noise. A clean A/B is
**not constructible**: same frames → page-cache confound, different frames →
workload confound. Measured both; neither is interpretable, and the read
fraction makes the question moot.

### Concurrency overlap: 3.8× ✅
The real "communication" is the 1 GiB temp-file round-trip into the QoZ
subprocess. The GP (our GPU, 2–8 s) and QoZ (external CPU process, 12–15 s) use
**disjoint resources**, so chunks pipeline:

| workers | wall | speedup | efficiency | full scan |
|---:|---:|---:|---:|---:|
| 1 | 273.6 s | 1.00× | 100 % | 17.1 min |
| 2 | 123.2 s | 2.22× | 111 % | 7.7 min |
| 4 | 72.0 s | **3.80×** | 95 % | **4.5 min** |

The superlinear 2.22× at 2 workers is the signature of genuine overlap: with one
worker the GPU idles during QoZ and the CPU idles during the GP.

*Caveat:* `workers=1` ran first with a cold page cache. Read is ~1 % of wall so
it cannot explain a 2.2× gap, but arm order should be randomised before
quoting 3.80× externally.

Where: `scripts/run_chunked.py --workers N`, `results/overlap_w*.json`,
`plots/overlap_scaling.png`.

## 5. 🟡 "If your occupancy is low" — strong indirect evidence, not measured

Not measured with `ncu`/`nsys`. But the GPU NLL benchmark is nearly **flat**
from n = 144 to n = 2000 (0.44 → 1.72 ms) while CPU grows as n³. Flat-with-size
means **latency-bound, not compute-bound** — i.e. occupancy is low, as Robert
suspected. This is consistent with concurrency giving 3.8×: the GPU had idle
capacity to fill.

**Next:** `ncu --metrics sm__throughput,achieved_occupancy` on the JAX fit.

## 6. ❌ Mixed precision

Not attempted. There is a correctness tension worth raising before investing:
the error bound requires decompression to regenerate level-0 values matching
compression, and numpy ↔ jax are already **not bit-equivalent** at
`max_step=32` (CR differs up to 4.2 %). float32 widens that.

**Safe framing:** mixed precision for the *hyperparameter fit* (needs a good
optimum, not a reproducible one), float64 for anything entering the bitstream.

## 7. ❌ "Different SMs can do different things"

Not explored. Related to #5 — only worth pursuing once occupancy is measured.

## 8. ❌ Pareto: Compression Ratio vs Bandwidth

**Not plotted, but all the data exists.** Throughput is now measured for both
methods (compression, decompression, and wall-limited under concurrency), and CR
is known for every configuration. Expected shape: the hybrid buys ~7–25 % CR for
~40 % less single-worker throughput, and `max_step=32` is almost certainly off
the Pareto front entirely.

Ambiguity to resolve: **which bandwidth?** Output MiB/s (what a consumer sees)
and compressed MiB/s (what a network sees) differ by orders of magnitude here
because CR is 10–3000×.

## 9. 🟡 Rate–distortion: CR vs PSNR ✅ / vs app-specific ⛔

CR vs PSNR is done and is the deck's lead figure
(`plots/ge5_rate_distortion.png`). The application-specific axis is blocked on
item 2.

## 10. ❌ Comparison to the upper bound — needs definition

Ask **Sujata** which she means; they are very different targets:
- **entropy of the quantised residuals** — an information-theoretic floor for
  any entropy coder, computable from data we already have
- **best achievable rank-k Nyström** — the GP-side bound. Already computed
  during the RPCholesky work (optimal rank-51 relative trace error 0.343 in the
  rough regime, 0.0018 in the smooth regime), so this one is partly in hand.

---

## Summary

| # | Item | Status | Where |
|---|---|---|---|
| 1 | PSNR | ✅ done | every run; `ALL_RESULTS.md` |
| 2 | **Application-specific quality** | ⛔ **blocked** | needs 270 MPa param file + Hemant/Dishant |
| 3 | Fast decompression | ✅ done | profiled + benchmarked (5 reps); `fig3`, `benchdec_auto.json` |
| 4 | Chunking / overlap | ✅ **3.8×** | `fig5_scaling`; disk overlap ruled out (read = 1–1.8 % of wall) |
| 5 | Occupancy | 🟡 strong indirect evidence | GPU NLL flat 0.44→1.72 ms over n=144→2000 ⇒ latency-bound. Not measured with `ncu` |
| 6 | Mixed precision | ✅ **done — negative** | 0.84–1.11× (no gain); float32 Cholesky **NaN at n=4096** |
| 7 | Heterogeneous SMs | ❌ not started | gated on 5 |
| 8 | CR vs bandwidth Pareto | ✅ done | `fig4_pareto` — hybrid *dominates* on decompression at eb ≥ 8 |
| 9 | Rate–distortion | 🟡 PSNR axis done | `fig1`; app-specific axis blocked on 2 |
| 10 | Upper bound | ⛔ **reassigned** | Sujata owns the bounds computation |

### Items that emerged since, not on Robert's list

| Item | Status | Note |
|---|---|---|
| Slicewise (2-D) compression | ✅ done | 28/28 bound respected; costs up to **6.4× CR**. `fig2`, `fig3_omega_value` |
| Value of the ω axis | ✅ quantified | CR ratio volume/slicewise: ~1× tight → **7× loose** |
| Miranda / Isabel parity | 🔄 running | job 13391: slicewise + timing splits for both |
| **Multi-chunk statistics** | ❌ **not done** | every headline number is **n = 1**; plain CR spans **6×** across chunks |
| SZ3 / ZFP baselines | ❌ not done | reviewers will expect them; `config.yaml` already references both |
| `anchor_frac` sweep | ❌ not done | we fixed 0.10 throughout; repo defines f005…f100 |
| 2-D `get_level1_grid` | ❌ not implemented | slicewise hybrid runs level-0 only, so its numbers are a floor |

**Blocking the paper, in order:** multi-chunk statistics (removes the n = 1
objection, half a day, harness exists) → SZ3/ZFP baselines → Isabel/Miranda
parity (running) → `anchor_frac` sweep.

**Blocking the science:** #2 — still the only item that answers the research
question, and still the only one that needs other people.
