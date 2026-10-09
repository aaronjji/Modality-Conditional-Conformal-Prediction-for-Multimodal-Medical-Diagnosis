"""
make_fig2_combined.py -- Fig. 2: OL3I coverage/actionability + CBIS actionability,
as one 3-panel image at width=\\textwidth (8pt fonts, Springer's stated minimum
lettering size for figures), replacing the two separately-sized images used before.

Reads already-computed summary CSVs; runs no new experiments.

Run:
    python scripts/make_fig2_combined.py
"""
from __future__ import annotations
import os
import sys

import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from plot_style import apply_paper_style, style_plot  # noqa


def main(out_path="figures/fig2_combined.png"):
    apply_paper_style()

    ol3i = pd.read_csv("results/ol3i_epoch200_lac/coverage_sweep_summary.csv")
    ol3i = ol3i[ol3i["group"] == "tab_only"]
    cbis = pd.read_csv("results/epoch200_lac/coverage_sweep_summary.csv")
    cbis = cbis[cbis["group"] == "tab_only"]

    fig, axes = plt.subplots(1, 3, figsize=(4.82, 1.45))

    # Panel 1: OL3I coverage (coverage face)
    ax = axes[0]
    for method in ["marginal", "mc2"]:
        d = ol3i[ol3i["method"] == method].sort_values("rate")
        (line,) = style_plot(ax, d, "rate", "coverage_mean", method)
        ax.fill_between(d["rate"], d["coverage_mean"] - d["coverage_std"],
                         d["coverage_mean"] + d["coverage_std"], color=line.get_color(), alpha=0.15)
    ax.axhline(0.90, color="black", linestyle=":", linewidth=0.7)
    ax.set_xlabel("img-missing rate")
    ax.set_ylabel("coverage")
    ax.set_title("OL3I: coverage")
    ax.set_ylim(0, 1.05)

    # Panel 2: OL3I actionability
    ax = axes[1]
    for method in ["marginal", "mc2"]:
        d = ol3i[ol3i["method"] == method].sort_values("rate")
        style_plot(ax, d, "rate", "actionable_rate_mean", method)
    ax.set_xlabel("img-missing rate")
    ax.set_ylabel("actionable rate")
    ax.set_title("OL3I: actionability")
    ax.set_ylim(0, 1.0)

    # Panel 3: CBIS actionability (informativeness face), incl. imputation baseline
    ax = axes[2]
    for method in ["marginal", "mc2", "imputation_marginal"]:
        d = cbis[cbis["method"] == method].sort_values("rate")
        (line,) = style_plot(ax, d, "rate", "actionable_rate_mean", method)
        ax.fill_between(d["rate"], (d["actionable_rate_mean"] - d["actionable_rate_std"]).clip(lower=0),
                         d["actionable_rate_mean"] + d["actionable_rate_std"], color=line.get_color(), alpha=0.15)
    ax.set_xlabel("img-missing rate")
    ax.set_ylabel("actionable rate")
    ax.set_title("CBIS: actionability")
    ax.set_ylim(0, 1.0)

    for ax in axes:
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.yaxis.set_major_locator(plt.MaxNLocator(5))

    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06),
               fontsize=7, frameon=False)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(out_path, dpi=300)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
