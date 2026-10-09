# -*- coding: utf-8 -*-
"""
fig_06_synthetic_multiclass.py -- the coverage face, made explicit (paper Fig. 1).

Both clinical datasets are binary, so a broken guarantee can only show up there
as degeneracy or as a modest shortfall. A controlled six-class study removes
that ceiling: on the image-missing subgroup marginal CP covers 0.455 against a
stated 0.90, flat across every test-time missingness rate, because the
miscalibration is fixed at calibration time and has nothing to do with how many
patients arrive incomplete. MC2 holds target throughout.

Reads results/synthetic_multiclass/coverage_sweep_summary.csv (30 seeds, 95%
CI). Runs no experiment.
"""
from __future__ import annotations
import os
import sys

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "..", "results",
                   "synthetic_multiclass", "coverage_sweep_summary.csv")
sys.path.insert(0, HERE)
import poster_style as ps  # noqa

TARGET = 0.90
HALO = [pe.withStroke(linewidth=4.5, foreground=ps.SURFACE)]


def main():
    ps.apply(base=16)
    d = pd.read_csv(CSV)
    d = d[d["group"] == "tab_only"]

    fig, ax = plt.subplots(figsize=(11.5, 7.6))
    ax.axhspan(0, TARGET, facecolor="#F4F4F4", edgecolor="none", zorder=0)
    ax.axhline(TARGET, color=ps.INK2, linestyle=(0, (5, 4)), linewidth=2.2, zorder=3)
    ax.text(0.805, TARGET + 0.012, "target  1 − α = 0.90", ha="right", va="bottom",
            fontsize=15.5, color=ps.INK2, fontweight="semibold", zorder=6)

    for method in ("mc2", "marginal"):
        st = ps.METHOD[method]
        m = d[d["method"] == method].sort_values("rate")
        ax.fill_between(m["rate"], m["coverage_mean"] - m["coverage_ci95"],
                        m["coverage_mean"] + m["coverage_ci95"],
                        color=st["color"], alpha=0.18, zorder=2)
        ax.plot(m["rate"], m["coverage_mean"], color=st["color"], marker=st["marker"],
                linestyle=st["linestyle"], markersize=11, linewidth=3.0,
                markeredgecolor=ps.SURFACE, markeredgewidth=1.8, zorder=5,
                label=st["label"])

    marg = d[d["method"] == "marginal"].sort_values("rate")
    mc2 = d[d["method"] == "mc2"].sort_values("rate")
    lo, hi = float(marg["coverage_mean"].mean()), float(mc2["coverage_mean"].mean())

    # the gap, bracketed
    xb = 0.55
    ax.annotate("", xy=(xb, hi), xytext=(xb, lo),
                arrowprops=dict(arrowstyle="<|-|>,head_width=0.42,head_length=0.8",
                                color=ps.CRITICAL, linewidth=3.0), zorder=7)
    ax.text(xb + 0.035, (lo + hi) / 2, f"≈ {100 * (hi - lo):.0f} pp",
            fontsize=30, fontweight="bold", color=ps.CRITICAL, va="center",
            ha="left", zorder=8, path_effects=HALO)
    ax.text(xb + 0.035, (lo + hi) / 2 - 0.075,
            "of coverage the stated\nguarantee does not have",
            fontsize=14.5, color=ps.CRITICAL, va="top", ha="left", linespacing=1.35,
            zorder=8, path_effects=HALO)

    ax.text(0.105, lo + 0.030, f"marginal split CP: {lo:.3f}, flat —\n"
                               "the shortfall is fixed at calibration time,\n"
                               "not by the missingness rate",
            fontsize=14.5, color=ps.ORANGE, va="bottom", linespacing=1.4, zorder=8,
            path_effects=HALO)
    ax.text(0.105, hi + 0.022, "MC² holds ≈ 0.90 at every rate",
            fontsize=14.5, color=ps.BLUE, va="bottom", zorder=8, path_effects=HALO)

    ax.set_xlim(0.06, 0.84)
    ax.set_ylim(0.32, 1.005)
    ax.set_xlabel("test-time image-missingness rate")
    ax.set_ylabel("coverage on the image-missing subgroup")
    ax.grid(alpha=0.55)
    ax.set_axisbelow(True)
    ax.set_ylim(0.40, 1.005)

    hx = ps.header_x(fig, ax)
    fig.text(hx, 1.075, "With six labels instead of two, the broken guarantee\n"
                           "has nowhere to hide",
             fontsize=22, fontweight="bold", color=ps.INK, va="top", linespacing=1.3)
    fig.text(hx, 0.962, "Controlled synthetic study, K = 6 · LAC, α = 0.1 · mean ± 95% "
                           "CI over 30 seeds",
             fontsize=14, color=ps.INK2, va="top")
    ps.save(fig, "06_synthetic_multiclass")


if __name__ == "__main__":
    main()
