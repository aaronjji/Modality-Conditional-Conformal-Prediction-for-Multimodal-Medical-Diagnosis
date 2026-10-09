# -*- coding: utf-8 -*-
"""
fig_02_method.py -- MC2 in one picture: the same scores, cut two ways.

Top row: every calibration score in one pool, with the single threshold read
off it. Bottom row: the identical scores split by which modalities arrived,
each cell with its own threshold. The histograms are real (CBIS-DDSM, 200
epochs, one seed) -- the image-missing cell has no mass above ~0.75 (max 0.738),
which is exactly why the pooled threshold at 0.997 is useless to it.

Equations (1) and (2) sit in a boxed inset; everything else on the figure is a
picture of them.

Data: poster/case_data.npz  (python poster/dump_case_data.py)
"""
from __future__ import annotations
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import poster_style as ps  # noqa

W, H = 17.5, 9.2
ASPECT = W / H
SCAN, LABS = "#D6DEE6", "#DCE4DC"
CELLS = [("both", "both modalities"), ("img_only", "image only"),
         ("tab_only", "tabular only")]


def fpanel(fig, x, y, w, h, facecolor, edgecolor, lw=2.0, z=1):
    fig.patches.append(FancyBboxPatch((x, y), w, h, transform=fig.transFigure,
                                      boxstyle="square,pad=0",
                                      facecolor=facecolor, edgecolor=edgecolor,
                                      linewidth=lw, zorder=z, figure=fig))


def patient(fig, ax, x, y, s, has_img, has_tab):
    """Two modality tiles drawn in figure coordinates (square, aspect-corrected)."""
    for i, (present, color) in enumerate(((has_img, SCAN), (has_tab, LABS))):
        xx = x + i * (s * 1.12)
        ax.add_patch(Rectangle((xx, y), s, s * ASPECT, transform=fig.transFigure,
                               facecolor=color if present else ps.HATCH_FILL,
                               edgecolor=ps.MUTED, linewidth=1.2, zorder=6,
                               hatch=None if present else "///"))
        if not present:
            ax.text(xx + s / 2, y + s * ASPECT / 2, "×", transform=fig.transFigure,
                    ha="center", va="center", fontsize=17, color=ps.CRITICAL,
                    fontweight="bold", zorder=7)


def arrow(fig, ax, p0, p1, color, lw=2.6, rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, transform=fig.transFigure,
                                 arrowstyle="-|>,head_width=0.34,head_length=0.7",
                                 color=color, linewidth=lw, zorder=8, mutation_scale=22,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=4, shrinkB=4))


def hist(ax, x, color, q, qlabel, tall=True):
    ax.hist(x, bins=np.linspace(0, 1, 41), color=color, alpha=0.75,
            edgecolor=ps.SURFACE, linewidth=0.4)
    ax.axvline(q, color=ps.INK, linewidth=2.6, zorder=5)
    ax.annotate(qlabel, xy=(q, ax.get_ylim()[1] * 0.92),
                xytext=(-8 if q > 0.5 else 8, 0), textcoords="offset points",
                ha="right" if q > 0.5 else "left", va="top",
                fontsize=14 if tall else 13, color=ps.INK, fontweight="bold")
    ax.set_zorder(4)
    ax.patch.set_alpha(0)
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=12 if tall else 11, colors=ps.MUTED)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(ps.RULE)



def main():
    ps.apply(base=15)
    d = np.load(os.path.join(HERE, "case_data.npz"), allow_pickle=True)
    s, g = d["cbis/cal_scores"], d["cbis/cal_groups"]
    q_pool = float(d["cbis/q_pooled"])

    fig = plt.figure(figsize=(W, H))
    bg = fig.add_axes([0, 0, 1, 1], zorder=2)   # above the panels (z=1) so the routing arrows show, below the histograms (z=4)
    bg.axis("off")

    fpanel(fig, 0.012, 0.545, 0.60, 0.385, ps.SURFACE, ps.RULE, lw=0.8)
    fpanel(fig, 0.012, 0.045, 0.60, 0.465, ps.SURFACE, ps.RULE, lw=0.8)

    # ---------------------------------------------------------------- row 1
    fig.text(0.030, 0.885, "MARGINAL SPLIT CP", fontsize=17, color=ps.ORANGE,
             fontweight="bold", va="center")
    fig.text(0.030, 0.845, "every calibration score in one pool", fontsize=14,
             color=ps.INK2, va="center")
    ax1 = fig.add_axes([0.175, 0.610, 0.295, 0.185])
    hist(ax1, s, ps.ORANGE, q_pool, f"q̂ = {q_pool:.4f}")
    ax1.set_xlabel("non-conformity score  s", fontsize=13, color=ps.INK2, labelpad=2)
    fig.text(0.168, 0.700, f"all patterns pooled\nn = {len(s)}", fontsize=14,
             color=ps.INK, fontweight="semibold", ha="right", va="center",
             linespacing=1.4)

    # ---------------------------------------------------------------- row 2
    fig.text(0.030, 0.470, "MC²  ·  MODALITY-CONDITIONAL CP   (ours)", fontsize=17,
             color=ps.BLUE, fontweight="bold", va="center")
    fig.text(0.030, 0.432, "the same scores, split by what arrived", fontsize=14,
             color=ps.INK2, va="center")

    cell_axes = {}
    for j, (key, name) in enumerate(CELLS):
        yy = 0.325 - j * 0.110
        ax = fig.add_axes([0.175, yy, 0.295, 0.085])
        q = float(d[f"cbis/q_{key}"])
        hist(ax, s[g == key], ps.BLUE, q, f"q̂ = {q:.4f}", tall=False)
        ax.text(-0.025, 0.5, f"{name}\nn = {int((g == key).sum())}",
                transform=ax.transAxes, ha="right", va="center", linespacing=1.4,
                fontsize=14, color=ps.INK, fontweight="semibold")
        if key == "tab_only":
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(ps.BLUE)
                sp.set_linewidth(2.0)
            ax.set_xlabel("non-conformity score  s", fontsize=13, color=ps.INK2, labelpad=2)
        cell_axes[key] = ax

    tab = cell_axes["tab_only"]
    tab.annotate("no mass\nabove ≈0.75", xy=(0.88, 0.10), xytext=(0.88, 0.95),
                 xycoords="axes fraction", textcoords="axes fraction",
                 fontsize=12.5, color=ps.BLUE, ha="center", va="top",
                 linespacing=1.35, zorder=6,
                 arrowprops=dict(arrowstyle="-|>", color=ps.BLUE, linewidth=1.6))

    # --------------------------------------------------- the routed patient
    fig.text(0.655, 0.905, "THE TEST PATIENT", fontsize=14, color=ps.MUTED,
             fontweight="bold", va="center")
    patient(fig, bg, 0.655, 0.775, 0.030, False, True)
    fig.text(0.655, 0.745, "the scan never arrived\ng(x) = tabular only", fontsize=13.5,
             color=ps.INK2, va="top", linespacing=1.4)

    arrow(fig, bg, (0.648, 0.806), (0.492, 0.712), ps.ORANGE, rad=0.20)
    arrow(fig, bg, (0.646, 0.772), (0.492, 0.120), ps.BLUE, rad=0.16)
    fig.text(0.566, 0.812, "pooled q̂", fontsize=13, color=ps.ORANGE,
             fontweight="semibold", ha="center", va="bottom", rotation=17)
    fig.text(0.556, 0.330, "its own cell's q̂", fontsize=13, color=ps.BLUE,
             fontweight="semibold", ha="center", rotation=72)

    # ------------------------------------------------------------- outcomes
    fpanel(fig, 0.655, 0.535, 0.335, 0.155, ps.SURFACE, ps.RULE, lw=0.8)
    fig.text(0.670, 0.655, "threshold from a population the\npatient is not in",
             fontsize=14, color=ps.CRITICAL, fontweight="semibold", va="center",
             linespacing=1.35)
    fig.text(0.670, 0.575, "returns { benign, malignant }\ncoverage 1.000, actionable 0.000",
             fontsize=14, color=ps.INK, va="center", linespacing=1.4)

    fpanel(fig, 0.655, 0.345, 0.335, 0.165, ps.SURFACE, ps.RULE, lw=0.8)
    fig.text(0.670, 0.472, "threshold from patients who also\narrived without a scan",
             fontsize=14, color=ps.BLUE, fontweight="semibold", va="center",
             linespacing=1.35)
    fig.text(0.670, 0.385, "returns { benign }\ncoverage 0.907, actionable 0.245",
             fontsize=14, color=ps.INK, va="center", linespacing=1.4)

    # ----------------------------------------------------- the boxed method
    fpanel(fig, 0.655, 0.045, 0.335, 0.265, ps.SURFACE, ps.RULE, lw=0.8)
    fig.text(0.670, 0.278, "THE WHOLE METHOD", fontsize=13.5, color=ps.MUTED,
             fontweight="bold", va="center")
    fig.text(0.670, 0.232,
             r"(1)   $\hat{q}_m=\lceil (n_m{+}1)(1-\alpha)\rceil / n_m$  quantile of",
             fontsize=15.5, color=ps.INK, va="center")
    fig.text(0.700, 0.190, r"$\{\, s(x_i,y_i)\; :\; g(x_i)=m \,\}$",
             fontsize=15.5, color=ps.INK, va="center")
    fig.text(0.670, 0.135,
             r"(2)   $\mathrm{P}\left(\, Y \in C(X) \;\mid\; g(X)=m \,\right) \geq 1-\alpha$",
             fontsize=15.5, color=ps.INK, va="center")
    fig.text(0.670, 0.085, "for every pattern m, finite-sample.\n"
                           "Cost: 3 stored scalars, no retraining.",
             fontsize=13.5, color=ps.INK2, va="center", linespacing=1.4)

    fig.text(0.005, 1.048, "One line of the recipe changes: which calibration scores "
                           "the threshold is read from",
             fontsize=23, fontweight="bold", color=ps.INK, va="top")
    fig.text(0.005, 1.000, "CBIS-DDSM, 200 epochs, one seed \u00b7 identical model, score "
                           "and data in both rows \u00b7 each cell on its own vertical scale",
             fontsize=14, color=ps.INK2, va="top")
    ps.save(fig, "02_method")


if __name__ == "__main__":
    main()
