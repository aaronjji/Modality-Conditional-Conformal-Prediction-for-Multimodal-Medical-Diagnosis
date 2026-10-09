# -*- coding: utf-8 -*-
"""
fig_p6_key_numbers.py -- the four numbers a passer-by should leave with.

A poster is read at two distances: the headline band is the far-distance read,
so each tile carries one figure and the sentence that makes it mean something.
Values are the 30-seed means reported in the paper (Tables 1-2, Fig. 3 and the
Limitations paragraph), not this poster's single-seed illustrations.

Pure drawing -- numbers are hard-coded from the paper and sourced per tile.
"""
from __future__ import annotations
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import poster_style as ps  # noqa

TILES = [
    dict(tag="OL3I · NO SCAN", color=ps.CRITICAL,
         hero="0.728", heroscale=1.0,
         line="the coverage marginal CP\nreally delivers on these\npatients while reporting 0.90",
         foot="MC² restores 0.908"),
    dict(tag="CBIS-DDSM · NO SCAN", color=ps.BLUE,
         hero="0 → 24.5%", heroscale=0.60,
         line="patients handed a confident\nsingle-label call instead of\n{benign, malignant}",
         foot="and coverage still 0.907"),
    dict(tag="6-CLASS STUDY", color=ps.CRITICAL,
         hero="−45 pp", heroscale=0.86,
         line="how far marginal CP\nunder-covers once the label\nspace is bigger than binary",
         foot="0.455 vs 0.90 · MC² holds target"),
    dict(tag="WHAT THE FIX COSTS", color=ps.BLUE,
         hero="3", heroscale=1.0,
         line="extra scalars stored — one\nthreshold per modality\npattern. No retraining.",
         foot="post-hoc; wraps any predictor"),
]


def main():
    ps.apply(base=15)
    fig, ax = plt.subplots(figsize=(17.0, 4.9))
    fig.subplots_adjust(left=0.004, right=0.998, top=0.99, bottom=0.01)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 25)
    ax.axis("off")

    w, gap = 23.2, 2.1
    for i, t in enumerate(TILES):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0.5), w, 23.0,
                                    boxstyle="square,pad=0",
                                    facecolor=ps.SURFACE, edgecolor=ps.RULE,
                                    linewidth=1.6, zorder=2))
        ax.add_patch(FancyBboxPatch((x, 21.6), w, 1.9,
                                    boxstyle="square,pad=0",
                                    facecolor=t["color"], edgecolor="none",
                                    linewidth=0, zorder=3, alpha=0.9))
        ax.text(x + 1.3, 22.5, t["tag"].upper(), fontsize=12.5, color=ps.SURFACE,
                va="center", fontweight="bold", zorder=4)
        ax.text(x + 1.3, 15.2, t["hero"], fontsize=52 * t["heroscale"], color=ps.INK,
                va="center", fontweight="bold", zorder=4)
        ax.text(x + 1.3, 7.4, t["line"], fontsize=14, color=ps.INK, va="center",
                linespacing=1.45, zorder=4)
        ax.text(x + 1.3, 2.2, t["foot"], fontsize=12.5, color=ps.INK2, va="center",
                zorder=4)

    ps.save(fig, "11_key_numbers")


if __name__ == "__main__":
    main()
