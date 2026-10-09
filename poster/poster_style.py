"""
poster_style.py -- one publication-style visual system for every figure.

Aesthetic target: a figure from a NeurIPS/ICML paper, not a slide. That means a
white ground, square corners, thin neutral rules, one restrained accent, and
type that behaves like caption text rather than a headline. Panels are drawn
with hairline borders instead of filled cards; missing data is a grey hatch
rather than a coloured overlay.

Colour: two data series carry the whole argument, so they get the two hues --
slate blue for MC2, terracotta for marginal CP. Both clear colour-blind
separation against each other on a white ground (worst-case protan dE 14.8,
normal-vision dE 25.3, both well above the 8 / 15 floors), and each series also
carries its own marker and dash pattern so nothing depends on hue alone. The
third slot (the imputation baseline, used in two figures) is a muted gold:
CVD dE 11.0 against terracotta, but below 3:1 contrast on white, so it is only
ever used directly labelled. Slate measures a hair under the chroma floor
(0.099 vs 0.10) -- deliberate, since the brief asks for a muted palette.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

# --- data series ------------------------------------------------------------
BLUE = "#2B5C8F"      # MC^2 (ours)                  -- slate
ORANGE = "#C05A46"    # marginal split CP            -- terracotta
AQUA = "#B79A2E"      # imputation + marginal CP     -- muted gold (label it)

MC2, MARGINAL, IMPUTE = BLUE, ORANGE, AQUA          # semantic aliases

# --- emphasis & status ------------------------------------------------------
CRITICAL = "#8F3521"  # a broken guarantee: text and rules only, never a fill
GOOD = "#3E7A5E"

# --- ink, rules, ground -----------------------------------------------------
INK = "#111111"
INK2 = "#444444"
MUTED = "#6E6E6E"
RULE = "#333333"      # panel borders and axis spines
GRID = "#DCDCDC"
SURFACE = "#FFFFFF"
PLANE = "#FFFFFF"
HATCH_EDGE = "#9A9A9A"   # grey diagonal hatch for "this modality never arrived"
HATCH_FILL = "#F2F2F2"
FILL_SOFT = "#F0F0F0"    # neutral fill for an inactive cell

METHOD = {
    "marginal": dict(color=ORANGE, linestyle="-", marker="o", label="Marginal split CP"),
    "mc2": dict(color=BLUE, linestyle="--", marker="s", label="MC$^2$ (ours)"),
    "imputation_marginal": dict(color=AQUA, linestyle=":", marker="^",
                                label="Imputation + marginal CP"),
}
# plain-text variants for labels drawn outside mathtext
METHOD_LABEL = {"marginal": "Marginal split CP", "mc2": "MC² (ours)",
                "imputation_marginal": "Imputation + marginal CP"}


def apply(base=11):
    """Publication defaults. `base` is the body size in points at the figure's
    own scale, so a 13-inch-wide figure reads like a full-width paper figure."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "font.size": base,
        "axes.titlesize": base + 1,
        "axes.titleweight": "bold",
        "axes.labelsize": base,
        "axes.labelcolor": INK,
        "xtick.labelsize": base - 1,
        "ytick.labelsize": base - 1,
        "legend.fontsize": base - 1,
        "text.color": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "axes.edgecolor": RULE,
        "axes.linewidth": 0.8,
        "axes.facecolor": SURFACE,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "lines.linewidth": 1.6,
        "lines.markersize": 5,
        "legend.frameon": False,
        "legend.handlelength": 2.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "patch.linewidth": 0.8,
        "hatch.linewidth": 0.6,
        "hatch.color": HATCH_EDGE,
        "figure.dpi": 110,
    })


def despine(ax, left=False, bottom=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if left:
        ax.spines["left"].set_visible(False)
    if bottom:
        ax.spines["bottom"].set_visible(False)


def header_x(fig, ax):
    """Figure-fraction x of the leftmost ink in `ax`, tick labels and axis label
    included.

    A title placed at the figure's own left edge floats in the gutter that the
    y-axis label reserves; placed here it lines up with the plot instead, and
    the gutter disappears from the saved figure.
    """
    fig.canvas.draw()
    bb = ax.get_tightbbox(fig.canvas.get_renderer())
    return bb.transformed(fig.transFigure.inverted()).x0


def save(fig, stem, outdir=None):
    """Write both a 400-dpi PNG (layout tools) and a vector PDF (print)."""
    import os
    outdir = outdir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
    os.makedirs(outdir, exist_ok=True)
    png = os.path.join(outdir, stem + ".png")
    pdf = os.path.join(outdir, stem + ".pdf")
    fig.savefig(png, dpi=400, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("saved", png, "+", os.path.basename(pdf))
