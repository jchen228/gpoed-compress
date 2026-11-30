# Research Notes

---

## 2026-11-03 — Update: sim/real gap explained; concrete plan for GP-QoZ CR improvement

### Revised understanding of the sim/real gap

The GP-SZ3-sim and GP-SZ3-real divergence is most likely explained by **L2+ dominance**, not by sim being invalid.

- GP is only applied at L0/L1, which is a small fraction of all grid points (stride=32 → L0+L1 ≈ 1/32² + 1/16² of points in 2D, even less in 3D).
- GP-SZ3-real reuses the SZ3-Interp bit rate per point for L2+, which is identical to the SZ3 baseline. So even if GP genuinely reduces L0/L1 cost, the total bit rate barely moves because L2+ dominates.
- The sim reports an H-based (Shannon entropy) estimate for L0/L1 that looks great in isolation — but since L0/L1 is a small fraction, the overall picture is not as dramatic as sim suggests.
- Shannon entropy vs real Huffman+zstd gap is typically small (Huffman is near-optimal for i.i.d.; zstd can even beat H by exploiting cross-symbol structure). So the coding step is not where the sim is misleading.

**Conclusion**: the sim results are not invalid — they correctly identify that GP residuals at L0/L1 have low entropy. The issue is that L0/L1 is not where the bits are. The GP gain needs to be large enough and/or applied to enough of the data to move the overall metric.

---

## 2026-11-03 — Plan: get GP-QoZ to show real CR improvement

### What GP-QoZ is doing right now
GP pre-pass predicts L0/L1 values and writes them as a precomputed array. QoZ reads this and encodes residuals from those GP predictions for L2+. The header stores GKS anchor coordinates + raw float32 values + GP hyperparameters.

**CR improves if**: QoZ payload (L2+ residual cost) decreases by more than the header overhead added by GP anchors.

### Diagnosis: look at the breakdown
From `breakdown_b2.png` — compare `header_bytes` vs `qoz_bytes` across EBs:
- If **header_bytes >> qoz_bytes**: anchor storage is the bottleneck. Reduce `anchor_frac`.
- If **qoz_bytes is similar to baseline SZ3-Interp**: GP predictions are not helping QoZ compress better — the precomputed L0/L1 values are not significantly closer to truth than cubic spline.

### Levers to try (in order of priority)

1. **Reduce `anchor_frac`** (e.g., 0.02–0.05 instead of 0.10)
   — Fewer raw anchors → smaller header. Risk: GP has less conditioning data → worse predictions.
   — Try a sweep: `anchor_frac` ∈ {0.02, 0.05, 0.10, 0.20} and plot CR vs anchor_frac.

2. **Compress anchors instead of storing raw**
   — Instead of storing GKS anchor values as raw float32, encode them with a very tight QoZ pass (or even losslessly). This directly cuts header cost without sacrificing GP quality.

3. **Increase `gp_levels`**
   — Apply GP to L0, L1, *and* L2 (gp_levels=3). More of the data is GP-predicted → more opportunity for QoZ to benefit from better initialization.
   — Cost: GP inference scales with number of conditioning points; may be slow for large volumes.

4. **Check whether QoZ is actually using the precomputed L0 values**
   — Verify that `--l0-precomputed` is being handled correctly inside QoZ's C++ code. If there is a bug where QoZ ignores or overwrites the GP predictions, the qoz_bytes would look identical to baseline regardless.
   — Quick sanity check: compare QoZ payload bytes with and without `--l0-precomputed` at the same EB. They should differ.

### Goal
Show at least a measurable CR improvement at one or more EBs compared to QoZ HPEZ or SZ3-Interp baseline. Even a modest gain (5–10% CR) at tight EBs is a meaningful result to build on.

---

## 2026-11-02 — Methods Review + Suspicious GP-SZ3-sim Results (original)

### TODO: Conceptual methods audit
Go through every method we have developed and compare them to the QoZ baseline at a conceptual level — not just empirically. Make sure we understand *why* each method does or doesn't improve on QoZ before drawing any conclusions.

### Concern: GP-QoZ may have drifted from the original idea
The original concept was a simple GP pre-pass on top of QoZ's existing interpolation pipeline. With all the changes made (encoder swaps, `gp_levels`, `anchor_frac`, L0 file writing, etc.), it's unclear whether the current GP-QoZ implementation still reflects that clean idea or whether it has accumulated complexity that obscures the core contribution.

Before the next round of experiments: confirm that GP-QoZ is doing exactly this — GP head selects and stores anchor points, QoZ handles L2+ residuals, GP contribution is strictly L0/L1 anchor prediction. Nothing else.
