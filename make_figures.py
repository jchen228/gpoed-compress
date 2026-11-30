#!/usr/bin/env python3
"""
make_figures.py
Produce publication-quality figures and a LaTeX table for the experimental section.

Figures (saved to figures/):
  fig1_cr_psnr.pdf     — Compression Ratio vs PSNR
  fig2_bitrate_psnr.pdf — Bitrate vs PSNR
  fig3_bitrate_ssim.pdf — Bitrate vs SSIM
  fig4_cr_ssim.pdf     — Compression Ratio vs SSIM

Table:
  table_stats.tex      — LaTeX table: CR / PSNR / SSIM at EB ∈ {1e-2, 1e-3, 1e-4}
"""

import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.interpolate import make_interp_spline
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
RESULTS_DIR = Path(__file__).parent / "results"
FIGURES_DIR = Path(__file__).parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# ── Matplotlib style ──────────────────────────────────────────────────────────
mpl.rcParams.update({
    "font.family":        "serif",
    "font.serif":         ["Times New Roman", "DejaVu Serif", "serif"],
    "mathtext.fontset":   "dejavuserif",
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
METHODS = ["cross_slice_gp", "global_slice_gp", "qoz_hpez", "sz3", "tthresh", "zfp"]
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
DASH = {
    "cross_slice_gp":  (1, 0),           # solid
    "global_slice_gp": (4, 1.5),         # dashed
    "qoz_hpez":        (1, 1),           # dotted
    "sz3":             (6, 1.5, 1, 1.5), # dash-dot
    "tthresh":         (3, 1),           # short dash
    "zfp":             (5, 1.5, 1, 1.5, 1, 1.5),  # dash-dot-dot
}
# Map to linestyle strings for compatibility
LS = {
    "cross_slice_gp":  "-",
    "global_slice_gp": "--",
    "qoz_hpez":        ":",
    "sz3":             "-.",
    "tthresh":         (0, (4, 1)),
    "zfp":             (0, (3, 1, 1, 1)),
}
LW = {m: (2.0 if "gp" in m else 1.5) for m in METHODS}

FIELDS        = ["U", "W", "QCLOUD"]
FIELD_TITLES  = {"U": "U (Wind-X)", "W": "W (Wind-Z)", "QCLOUD": "QCLOUD (Cloud Water)"}

# ── Load data ─────────────────────────────────────────────────────────────────
dfs = {
    "U":      pd.read_csv(RESULTS_DIR / "results_U.csv"),
    "W":      pd.read_csv(RESULTS_DIR / "results_W.csv"),
    "QCLOUD": pd.read_csv(RESULTS_DIR / "results_QCLOUD.csv"),
}
df_all = pd.concat(dfs.values(), ignore_index=True)


# ── Smooth-line helper ────────────────────────────────────────────────────────
def smooth(x, y, n=400, log_x=False, log_y=False):
    """Cubic spline in (optionally) log space for smooth publication curves."""
    xs, ys = np.array(x, dtype=float), np.array(y, dtype=float)
    # Drop non-finite and sort
    ok = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[ok], ys[ok]
    idx = np.argsort(xs)
    xs, ys = xs[idx], ys[idx]
    # Deduplicate
    _, ui = np.unique(xs, return_index=True)
    xs, ys = xs[ui], ys[ui]
    if len(xs) < 3:
        return xs, ys
    # Transform
    xu = np.log10(xs) if log_x else xs.copy()
    yu = np.log10(ys) if log_y else ys.copy()
    k  = min(3, len(xu) - 1)
    spl = make_interp_spline(xu, yu, k=k)
    xnew = np.linspace(xu.min(), xu.max(), n)
    ynew = spl(xnew)
    # Back-transform (clip before exponentiation to avoid overflow)
    xout = 10**np.clip(xnew, -300, 300) if log_x else xnew
    yout = 10**np.clip(ynew, -300, 300) if log_y else ynew
    return xout, yout


# ── Generic 3-panel figure builder ───────────────────────────────────────────
def make_3panel_figure(xcol, ycol, xscale, yscale,
                       xlabel, ylabel, fname,
                       xlim=None, ylim=None, legend_field="U"):
    """
    Build a 3-panel (one per field) figure comparing all methods.
    xcol / ycol  : column names in the dataframe
    xscale/yscale: 'log' or 'linear'
    """
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.55), sharey=False)

    for ax, field in zip(axes, FIELDS):
        sub = dfs[field]
        for m in METHODS:
            md = sub[sub.method == m].sort_values(xcol)
            if md.empty:
                continue
            x, y = md[xcol].values, md[ycol].values
            # Remove non-positive for log axes
            if xscale == "log":
                ok = (x > 0) & (y > 0 if yscale == "log" else np.isfinite(y))
                x, y = x[ok], y[ok]
            if yscale == "log":
                ok = y > 0
                x, y = x[ok], y[ok]
            if len(x) < 2:
                continue
            xs, ys = smooth(x, y,
                            log_x=(xscale == "log"),
                            log_y=(yscale == "log"))
            ax.plot(xs, ys,
                    color=COLORS[m], ls=LS[m], lw=LW[m],
                    label=LABELS[m])

        ax.set_xscale(xscale)
        ax.set_yscale(yscale)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel if field == "U" else "")
        ax.set_title(FIELD_TITLES[field])
        ax.grid(True, which="both")
        ax.tick_params(which="both", direction="in", top=True, right=True)
        if xlim:
            ax.set_xlim(xlim)
        if ylim:
            ax.set_ylim(ylim)

    # Shared legend below the figure
    handles, labels = axes[0].get_legend_handles_labels()
    if len(handles) == 0:
        handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=len(METHODS), framealpha=0.9,
               bbox_to_anchor=(0.5, -0.08), fontsize=7.5,
               handlelength=2.4, columnspacing=1.2)
    fig.tight_layout(rect=[0, 0.06, 1, 1])

    out = FIGURES_DIR / fname
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    print(f"  Saved {fname}.pdf / .png")


# ── Figure 1: CR vs PSNR ─────────────────────────────────────────────────────
print("Generating figures...")
make_3panel_figure(
    xcol="psnr_db", ycol="cr",
    xscale="linear", yscale="log",
    xlabel="PSNR (dB)", ylabel="Compression Ratio",
    fname="fig1_cr_psnr",
)

# ── Figure 2: Bitrate vs PSNR ─────────────────────────────────────────────────
make_3panel_figure(
    xcol="bitrate", ycol="psnr_db",
    xscale="log", yscale="linear",
    xlabel="Bitrate (bits/element)", ylabel="PSNR (dB)",
    fname="fig2_bitrate_psnr",
)

# ── Figure 3: Bitrate vs (1 − SSIM) ──────────────────────────────────────────
# 1−SSIM on log scale spreads the high-quality end where SSIM→1
def make_ssim_figure(ycol_is_ssim, fname, ylabel, xlabel):
    """
    Like make_3panel_figure but maps SSIM → 1−SSIM on the SSIM axis (log scale).
    ycol_is_ssim=True  → ssim on y-axis (CR vs 1−SSIM, x=1−SSIM)
    ycol_is_ssim=False → ssim on x-axis (bitrate vs 1−SSIM, y=1−SSIM becomes x)
    """
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.55), sharey=False)
    for ax, field in zip(axes, FIELDS):
        sub = dfs[field]
        for m in METHODS:
            md = sub[sub.method == m].sort_values("ssim")
            if md.empty:
                continue
            ssim = md["ssim"].values
            one_minus = 1.0 - ssim
            # Drop points where 1−SSIM ≤ 0 (perfect reconstruction, not useful on log)
            if ycol_is_ssim:
                # x = 1−SSIM (log), y = CR (log)
                cr  = md["cr"].values
                ok  = (one_minus > 0) & (cr > 0)
                x, y = one_minus[ok], cr[ok]
                xs, ys = smooth(x, y, log_x=True, log_y=True)
                ax.set_xscale("log"); ax.set_yscale("log")
                ax.set_xlabel(xlabel)
                ax.set_ylabel(ylabel if field == "U" else "")
            else:
                # x = bitrate (log), y = 1−SSIM (log)
                br  = md["bitrate"].values
                ok  = (one_minus > 0) & (br > 0)
                x, y = br[ok], one_minus[ok]
                xs, ys = smooth(x, y, log_x=True, log_y=True)
                ax.set_xscale("log"); ax.set_yscale("log")
                ax.set_xlabel(xlabel)
                ax.set_ylabel(ylabel if field == "U" else "")
            if len(xs) < 2:
                continue
            ax.plot(xs, ys, color=COLORS[m], ls=LS[m], lw=LW[m], label=LABELS[m])

        ax.set_title(FIELD_TITLES[field])
        ax.grid(True, which="both")
        ax.tick_params(which="both", direction="in", top=True, right=True)

    handles, labels = axes[0].get_legend_handles_labels()
    if not handles:
        handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=len(METHODS), framealpha=0.9,
               bbox_to_anchor=(0.5, -0.08), fontsize=7.5,
               handlelength=2.4, columnspacing=1.2)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    out = FIGURES_DIR / fname
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    print(f"  Saved {fname}.pdf / .png")


make_ssim_figure(
    ycol_is_ssim=False,
    fname="fig3_bitrate_ssim",
    xlabel="Bitrate (bits/element)",
    ylabel="1 − SSIM",
)

# ── Figure 4: CR vs (1 − SSIM) ───────────────────────────────────────────────
make_ssim_figure(
    ycol_is_ssim=True,
    fname="fig4_cr_ssim",
    xlabel="1 − SSIM",
    ylabel="Compression Ratio",
)

# ── Table ─────────────────────────────────────────────────────────────────────
TABLE_EBS = [0.01, 0.001, 0.0001]  # relative EB values

def nearest_eb(df, eb_target, tol=0.05):
    """Return rows whose eb_rel is within tol of eb_target (log-relative)."""
    return df[np.abs(np.log10(df.eb_rel) - np.log10(eb_target)) < tol]


def fmt(v, digits=2):
    if not np.isfinite(v): return "—"
    return f"{v:.{digits}f}"


# ── Print table ───────────────────────────────────────────────────────────────
print("\n" + "="*110)
print(f"{'Field':<8} {'EB':<7} {'Method':<20} {'CR':>8} {'PSNR(dB)':>10} {'SSIM':>7} {'Bitrate':>9}")
print("="*110)

for field in FIELDS:
    sub = dfs[field]
    for eb in TABLE_EBS:
        rows = nearest_eb(sub, eb)
        for m in METHODS:
            mrow = rows[rows.method == m]
            if mrow.empty:
                continue
            r = mrow.iloc[0]
            print(f"{field:<8} {eb:<7.0e} {LABELS[m]:<20} "
                  f"{r.cr:>8.2f} {r.psnr_db:>10.2f} {r.ssim:>7.5f} {r.bitrate:>9.4f}")
    print("-"*110)

# ── LaTeX table ───────────────────────────────────────────────────────────────
def write_latex_table(field):
    sub = dfs[field]
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{" + f"Compression results for field {field} at three relative error bounds." + r"}")
    lines.append(r"\label{tab:" + field.lower() + r"}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{l l r r r r}")
    lines.append(r"\toprule")
    lines.append(r"Method & $\varepsilon_r$ & CR & PSNR (dB) & SSIM & Bitrate \\")
    lines.append(r"\midrule")

    for ei, eb in enumerate(TABLE_EBS):
        rows = nearest_eb(sub, eb)
        if ei > 0:
            lines.append(r"\midrule")
        for m in METHODS:
            mrow = rows[rows.method == m]
            if mrow.empty:
                continue
            r  = mrow.iloc[0]
            eb_str = f"$10^{{{int(round(np.log10(eb)))}}}$"
            lines.append(
                f"{LABELS[m]} & {eb_str} & "
                f"{fmt(r.cr)} & {fmt(r.psnr_db)} & "
                f"{fmt(r.ssim, 4)} & {fmt(r.bitrate, 4)} \\\\"
            )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


tex_path = FIGURES_DIR / "table_stats.tex"
with open(tex_path, "w") as f:
    for field in FIELDS:
        f.write(write_latex_table(field))
        f.write("\n\n")
print(f"\nLaTeX tables → {tex_path}")
print(f"\nAll outputs in: {FIGURES_DIR}/")
