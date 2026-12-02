#!/usr/bin/env python3
"""
make_qvapor_figures.py
Post-processes results_QVAPOR.csv and generates:
  figures/fig_qvapor_5panel.pdf/.png  — 5-panel figure
  figures/fig_qvapor_cr_psnr.pdf/.png — single-panel CR vs PSNR

Axis convention: bitrate / CR on x-axis, PSNR / SSIM on y-axis.
Run after benchmark_comprehensive.py finishes.
"""

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.interpolate import make_interp_spline
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
RESULTS_CSV = Path(__file__).parent / "results" / "results_QVAPOR.csv"
FIGURES_DIR  = Path(__file__).parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# ── Load & post-process ───────────────────────────────────────────────────────
df = pd.read_csv(RESULTS_CSV)

# Add MSE column if missing
if "mse" not in df.columns:
    dr = df["eb_abs"] / df["eb_rel"]
    df["mse"] = (dr / 10 ** (df["psnr_db"] / 20)) ** 2
    df.to_csv(RESULTS_CSV, index=False)
    print("Added 'mse' column to CSV.")

print(f"Loaded {len(df)} rows, methods: {sorted(df.method.unique())}")

# ── Matplotlib style ──────────────────────────────────────────────────────────
mpl.rcParams.update({
    "font.family":        "serif",
    "font.serif":         ["Times New Roman", "DejaVu Serif", "serif"],
    "mathtext.fontset":   "stix",
    "font.size":          9,
    "axes.labelsize":     9,
    "axes.titlesize":     10,
    "axes.titleweight":   "bold",
    "legend.fontsize":    7.5,
    "xtick.labelsize":    8,
    "ytick.labelsize":    8,
    "lines.linewidth":    1.6,
    "axes.linewidth":     0.7,
    "grid.linewidth":     0.4,
    "grid.alpha":         0.35,
    "grid.linestyle":     ":",
    "figure.dpi":         150,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.05,
})

# ── Method styling ────────────────────────────────────────────────────────────
METHODS = ["cross_slice_gp", "global_slice_gp", "qoz_hpez"]
LABELS = {
    "cross_slice_gp":  "Cross-slice GP",
    "global_slice_gp": "Global-slice GP",
    "qoz_hpez":        "QoZ HPEZ",
    "sz3":             "SZ3",
    "tthresh":         "T-THRESH",
    "zfp":             "ZFP",
}
COLORS = {
    "cross_slice_gp":  "#2a78d6",
    "global_slice_gp": "#1baf7a",
    "qoz_hpez":        "#eb6834",
    "sz3":             "#6250d6",
    "tthresh":         "#008300",
    "zfp":             "#e34948",
}
LS = {
    "cross_slice_gp":  "-",
    "global_slice_gp": "--",
    "qoz_hpez":        ":",
    "sz3":             "-.",
    "tthresh":         (0, (4, 1)),
    "zfp":             (0, (3, 1, 1, 1)),
}
LW = {m: (2.0 if "gp" in m else 1.5) for m in METHODS}

# Only plot methods that exist in the data
ACTIVE = [m for m in METHODS if m in df.method.unique()]
print(f"Plotting: {ACTIVE}")


# ── Smooth-line helper ────────────────────────────────────────────────────────
def smooth(x, y, n=400, log_x=False, log_y=False):
    xs, ys = np.array(x, dtype=float), np.array(y, dtype=float)
    ok = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[ok], ys[ok]
    idx = np.argsort(xs)
    xs, ys = xs[idx], ys[idx]
    _, ui = np.unique(xs, return_index=True)
    xs, ys = xs[ui], ys[ui]
    if len(xs) < 3:
        return xs, ys
    xu = np.log10(xs) if log_x else xs.copy()
    yu = np.log10(ys) if log_y else ys.copy()
    k  = min(3, len(xu) - 1)
    spl = make_interp_spline(xu, yu, k=k)
    xnew = np.linspace(xu.min(), xu.max(), n)
    ynew = spl(xnew)
    xout = 10**np.clip(xnew, -300, 300) if log_x else xnew
    yout = 10**np.clip(ynew, -300, 300) if log_y else ynew
    return xout, yout


def plot_curve(ax, m, xcol, ycol, xscale, yscale):
    md = df[df.method == m].sort_values(xcol)
    if md.empty:
        return
    x, y = md[xcol].values, md[ycol].values
    if xscale == "log":
        ok = x > 0
        x, y = x[ok], y[ok]
    if yscale == "log":
        ok = y > 0
        x, y = x[ok], y[ok]
    if len(x) < 2:
        return
    xs, ys = smooth(x, y, log_x=(xscale == "log"), log_y=(yscale == "log"))
    ax.plot(xs, ys, color=COLORS[m], ls=LS[m], lw=LW[m], label=LABELS[m])


# ── Single-panel: CR vs PSNR ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(3.5, 3.5))
for m in ACTIVE:
    plot_curve(ax, m, xcol="cr", ycol="psnr_db", xscale="log", yscale="linear")

ax.set_xscale("log")
ax.set_xlabel("Compression Ratio")
ax.set_ylabel("PSNR (dB)")
ax.set_title("QVAPOR (Water Vapor)", fontsize=10, fontweight="bold")
ax.grid(True, which="both")
ax.tick_params(which="both", direction="in", top=True, right=True)
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, framealpha=0.9,
           bbox_to_anchor=(0.5, -0.08), fontsize=7.5, handlelength=2.4)
fig.tight_layout(rect=[0, 0.18, 1, 1])

out = FIGURES_DIR / "fig_qvapor_cr_psnr"
fig.savefig(out.with_suffix(".pdf"))
fig.savefig(out.with_suffix(".png"))
plt.close(fig)
print("  Saved fig_qvapor_cr_psnr.pdf/.png")


# ── 5-panel figure ────────────────────────────────────────────────────────────
# Square panels: each axes is forced to equal aspect via a fixed subplot size.
# 5 columns × 1 row; each panel is 2.6 in square with 0.55 in gaps.
PANEL_SIZE = 2.6   # inches per panel (square)
N_PANELS   = 5
HGAP       = 0.55  # horizontal gap between panels (inches)
LEFT_PAD   = 0.60  # left margin
RIGHT_PAD  = 0.20  # right margin
TOP_PAD    = 0.45  # top margin (for suptitle)
BOT_PAD    = 0.70  # bottom margin (for legend)

fig_w = LEFT_PAD + N_PANELS * PANEL_SIZE + (N_PANELS - 1) * HGAP + RIGHT_PAD
fig_h = TOP_PAD + PANEL_SIZE + BOT_PAD

fig = plt.figure(figsize=(fig_w, fig_h))

def panel_rect(i):
    """Return [left, bottom, width, height] in figure-fraction for panel i."""
    l = (LEFT_PAD  + i * (PANEL_SIZE + HGAP)) / fig_w
    b = BOT_PAD / fig_h
    w = PANEL_SIZE / fig_w
    h = PANEL_SIZE / fig_h
    return [l, b, w, h]

panels = [
    ("cr",      "psnr_db", "log", "linear", "Compression Ratio",     "PSNR (dB)"),
    ("bitrate", "psnr_db", "log", "linear", "Bitrate (bits/element)", "PSNR (dB)"),
    ("cr",      "ssim",    "log", "linear", "Compression Ratio",     "SSIM"),
    ("bitrate", "ssim",    "log", "linear", "Bitrate (bits/element)", "SSIM"),
]

axes = [fig.add_axes(panel_rect(i)) for i in range(4)]

for ax, (xcol, ycol, xscale, yscale, xlabel, ylabel) in zip(axes, panels):
    for m in ACTIVE:
        plot_curve(ax, m, xcol=xcol, ycol=ycol, xscale=xscale, yscale=yscale)
    ax.set_xscale(xscale)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.grid(True, which="both")
    ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=7.5)

# Panel 5: Error Bound vs Compression Speed
ax5 = fig.add_axes(panel_rect(4))
for m in ACTIVE:
    md = df[df.method == m].sort_values("eb_rel")
    if md.empty or "comp_speed_mbs" not in md.columns:
        continue
    x = md["eb_rel"].values
    y = md["comp_speed_mbs"].values
    ok = (x > 0) & (y > 0)
    if ok.sum() < 2:
        continue
    xs, ys = smooth(x[ok], y[ok], log_x=True, log_y=True)
    ax5.plot(xs, ys, color=COLORS[m], ls=LS[m], lw=LW[m], label=LABELS[m])

ax5.set_xscale("log")
ax5.set_yscale("log")
ax5.set_xlabel("Error Bound ($\\varepsilon_r$)", fontsize=8)
ax5.set_ylabel("Comp. Speed (MB/s)", fontsize=8)
ax5.grid(True, which="both")
ax5.tick_params(which="both", direction="in", top=True, right=True, labelsize=7.5)

# Shared figure title
fig.text(0.5, 1.0 - TOP_PAD * 0.35 / fig_h,
         "QVAPOR (Water Vapor) — Compression Results",
         ha="center", va="top", fontsize=11, fontweight="bold")

# Shared legend centered below the panels
handles, labels = ax5.get_legend_handles_labels()
if not handles:
    handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=len(ACTIVE),
           framealpha=0.9, bbox_to_anchor=(0.5, 0.01),
           fontsize=8.5, handlelength=2.4, columnspacing=1.2)

out5 = FIGURES_DIR / "fig_qvapor_5panel"
fig.savefig(out5.with_suffix(".pdf"))
fig.savefig(out5.with_suffix(".png"))
plt.close(fig)
print("  Saved fig_qvapor_5panel.pdf/.png")

print(f"\nAll figures written to {FIGURES_DIR}/")
