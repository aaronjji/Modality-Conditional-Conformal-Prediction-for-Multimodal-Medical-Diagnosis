# -*- coding: utf-8 -*-
"""
fig_p4_prevalence_swap.py -- the controlled swap that names the cause.

Redundancy is the natural first hypothesis for why two datasets fail in
opposite ways; the swap rules it out. Holding each dataset's modality structure
fixed and changing ONLY the positive rate (down-sampling patients, never
duplicating them) moves marginal CP's coverage across the target line -- in
opposite directions on the two datasets. One lane per arm; the arrows are the
swap.

Reads results/prevalence_mechanism_table.csv (30 seeds, 95% CIs, 200-epoch
regime). Runs no experiment.
"""
from __future__ import annotations
import os
import re
import sys

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = os.path.join(HERE, "..", "results",
                     "prevalence_mechanism_table.csv")
sys.path.insert(0, HERE)
import poster_style as ps  # noqa

TARGET = 0.90
HALO = [pe.withStroke(linewidth=4.5, foreground=ps.SURFACE)]

# lane y, dataset key, prevalence key, tick label
LANES = [
    (3.0, "cbis", "original", "CBIS-DDSM\n40.8% positive  (as published)"),
    (2.0, "cbis", "rare", "CBIS-DDSM\n4.4% positive  (down-sampled)"),
    (1.0, "ol3i", "original", "OL3I\n4.4% positive  (as published)"),
    (0.0, "ol3i", "rebalanced", "OL3I\n40% positive  (re-balanced)"),
]
SWAPS = [(3.0, 2.0, "drop positive patients\n— nothing else changes"),
         (1.0, 0.0, "drop negative patients\n— nothing else changes")]


def parse(cell):
    m = re.match(r"([\d.]+)\s*\[([\d.]+),([\d.]+)\]", str(cell))
    return tuple(float(v) for v in m.groups())


def main():
    ps.apply(base=16)
    df = pd.read_csv(TABLE)
    df = df[df["epochs"] == 200]

    fig, ax = plt.subplots(figsize=(14.0, 7.0))
    ax.axvspan(0.60, TARGET, facecolor="#F4F4F4", edgecolor="none", zorder=0)
    ax.axvline(TARGET, color=ps.INK2, linestyle=(0, (5, 4)), linewidth=2.0, zorder=2)
    ax.axhline(1.5, color=ps.GRID, linewidth=1.6, zorder=1)

    pos = {}
    for y, key, prev_key, _lab in LANES:
        r = df[(df["dataset"] == key) & (df["prevalence"] == prev_key)].iloc[0]
        mc, lo, hi = parse(r["marg_cov"])
        cc = parse(r["mc2_cov"])[0]
        act_m, act_c = float(r["marg_act"]), float(r["mc2_act"])
        pos[(key, prev_key)] = (mc, y)

        ax.errorbar(mc, y, xerr=[[mc - lo], [hi - mc]], fmt="none", ecolor=ps.ORANGE,
                    elinewidth=2.4, capsize=7, alpha=0.8, zorder=3)
        ax.plot(mc, y, marker="o", markersize=21, color=ps.ORANGE,
                markeredgecolor=ps.SURFACE, markeredgewidth=2.8, zorder=5)
        ax.plot(cc, y, marker="s", markersize=16, color=ps.BLUE,
                markeredgecolor=ps.SURFACE, markeredgewidth=2.4, zorder=5)

        broken = hi < TARGET or mc >= 0.999
        ax.text(mc, y + 0.14, f"{mc:.3f}", ha="center", va="bottom", fontsize=19,
                fontweight="bold", color=ps.CRITICAL if broken else ps.INK,
                path_effects=HALO, zorder=7)
        verdict = ("under-covers" if hi < TARGET else
                   ("vacuous sets" if mc >= 0.999 else "on target"))
        ax.text(mc, y - 0.17, f"{verdict}\nactionable {act_m:.3f}", ha="center", va="top",
                fontsize=13.5, color=ps.CRITICAL if broken else ps.INK2,
                linespacing=1.3, path_effects=HALO, zorder=7)
        # top lane: the swap arrow sweeps through the space above the marker,
        # so that one label hangs below instead
        ha_c = "right" if cc > 0.93 else "center"
        below = y == 3.0
        ax.text(cc + (-0.006 if ha_c == "right" else 0),
                y - 0.17 if below else y + 0.15,
                f"{cc:.3f}  ·  actionable {act_c:.3f}", ha=ha_c,
                va="top" if below else "bottom", fontsize=13.5, color=ps.BLUE,
                path_effects=HALO, zorder=7)

    for y0, y1, note in SWAPS:
        key = "cbis" if y0 == 3.0 else "ol3i"
        (x0, _), (x1, _) = pos[(key, LANES[int(3 - y0)][2])], pos[(key, LANES[int(3 - y1)][2])]
        ax.annotate("", xy=(x1, y1 + 0.30), xytext=(x0, y0 - 0.30),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.42,head_length=0.85",
                                    color=ps.INK2, alpha=0.55, linewidth=3.2,
                                    shrinkA=26, shrinkB=26,
                                    connectionstyle="arc3,rad=0.25"), zorder=4)
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 - 0.02, note, ha="center", va="center",
                fontsize=13.5, color=ps.INK2, linespacing=1.3, style="italic",
                path_effects=HALO, zorder=7)

    ax.text(0.645, 3.72, "COVERAGE VIOLATED", fontsize=15.5, color=ps.CRITICAL,
            fontweight="semibold", ha="left", va="center")
    ax.text(TARGET + 0.006, 3.72, "target 0.90", fontsize=15.5, color=ps.INK2,
            fontweight="semibold", ha="left", va="center")

    ax.set_xlim(0.618, 1.038)
    ax.set_ylim(-0.75, 3.95)
    ax.set_yticks([y for y, *_ in LANES])
    ax.set_yticklabels([lab for *_, lab in LANES], fontsize=15, linespacing=1.4)
    ax.tick_params(axis="y", length=0, pad=12, labelcolor=ps.INK)
    ax.set_xlabel("coverage on the image-missing subgroup   ·   200-epoch regime, "
                  "30 seeds, 95% CI")
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(handles=[
        Line2D([], [], marker="o", markersize=16, linestyle="none", color=ps.ORANGE,
               markeredgecolor=ps.SURFACE, markeredgewidth=2.2, label="Marginal split CP"),
        Line2D([], [], marker="s", markersize=14, linestyle="none", color=ps.BLUE,
               markeredgecolor=ps.SURFACE, markeredgewidth=2.2, label="MC² (ours)")],
        loc="upper left", bbox_to_anchor=(0.015, 0.90), fontsize=15,
        labelspacing=0.5, ncol=2, columnspacing=1.6)

    hx = ps.header_x(fig, ax)
    fig.text(hx, 1.095, "Change only the class prevalence and the failure flips sides",
             fontsize=23, fontweight="bold", color=ps.INK, va="top")
    fig.text(hx, 1.025, "Everything but the positive rate is held fixed inside each "
                           "dataset; patients are dropped, never duplicated\nThe OL3I "
                           "re-balanced cell is small (n ≈ 40) and flagged as confirmatory",
             fontsize=14, color=ps.INK2, va="top", linespacing=1.45)
    ps.save(fig, "05_prevalence_swap")


if __name__ == "__main__":
    main()
