"""
make_fig3_combined.py -- Fig. 3: alpha sweep (coverage, actionability) + LAC vs.
APS score comparison, as one 2x2-panel image at width=\\textwidth (8pt fonts,
Springer's stated minimum lettering size for figures), replacing the two
separately-sized stacked images used before.

Reads already-computed summary CSVs; runs no new experiments.

Run:
    python scripts/make_fig3_combined.py
"""
from __future__ import annotations
import os
import sys

import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from plot_style import apply_paper_style, style_plot  # noqa

REGIMES = [25, 200]
STYLES = {25: "-", 200: "--"}
SCORE_COMBOS = [("results/epoch25_lac", "LAC"), ("results/epoch25_aps", "APS")]


def main(out_path="figures/fig3_combined.png"):
    apply_paper_style()

    alpha_summary = pd.read_csv("results/alpha_sweep_ablation_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(4.82, 2.35))

    # Top row: alpha sweep (coverage, actionability). Method = color+marker (matches
    # the rest of the paper); regime = linestyle (solid 25ep, dashed 200ep), noted in
    # the LaTeX caption rather than a second in-panel legend, since the curves span
    # most of both panels and any in-panel legend placement collides with data.
    ax = axes[0, 0]
    for epochs in REGIMES:
        d = alpha_summary[alpha_summary["epochs"] == epochs].sort_values("alpha")
        ls = STYLES[epochs]
        marg_label = "marginal" if epochs == 25 else None
        mc2_label = "MC$^2$ (ours)" if epochs == 25 else None
        ax.plot(d["alpha"], 1 - d["alpha"], "k:", linewidth=0.6)
        ax.errorbar(d["alpha"], d["marginal_coverage_mean"], yerr=d["marginal_coverage_std"],
                    color="tab:red", linestyle=ls, marker="x", markersize=3, markeredgewidth=1,
                    label=marg_label)
        ax.errorbar(d["alpha"], d["mc2_coverage_mean"], yerr=d["mc2_coverage_std"],
                    color="tab:blue", linestyle=ls, marker="o", markersize=3, label=mc2_label)
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel("coverage")
    ax.set_title(r"Coverage vs. $\alpha$")
    ax.legend(loc="lower left", fontsize=5.5, frameon=True)

    ax = axes[0, 1]
    for epochs in REGIMES:
        d = alpha_summary[alpha_summary["epochs"] == epochs].sort_values("alpha")
        ls = STYLES[epochs]
        ax.plot(d["alpha"], d["marginal_actionable_mean"], color="tab:red", linestyle=ls,
                marker="x", markersize=3, markeredgewidth=1)
        ax.errorbar(d["alpha"], d["mc2_actionable_mean"], yerr=d["mc2_actionable_std"],
                    color="tab:blue", linestyle=ls, marker="o", markersize=3)
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel("actionable rate")
    ax.set_title(r"Actionability vs. $\alpha$")

    # Bottom row: LAC vs APS score comparison
    for i, (result_dir, score_label) in enumerate(SCORE_COMBOS):
        ax = axes[1, i]
        df = pd.read_csv(os.path.join(result_dir, "coverage_sweep_summary.csv"))
        sub = df[df["group"] == "tab_only"]
        for method in ["marginal", "mc2", "imputation_marginal"]:
            d = sub[sub["method"] == method].sort_values("rate")
            (line,) = style_plot(ax, d, "rate", "actionable_rate_mean", method)
            ax.fill_between(d["rate"], (d["actionable_rate_mean"] - d["actionable_rate_std"]).clip(lower=0),
                             d["actionable_rate_mean"] + d["actionable_rate_std"],
                             color=line.get_color(), alpha=0.15)
        ax.set_xlabel("img-missing rate")
        ax.set_ylabel("actionable rate")
        ax.set_title(f"{score_label} score (25ep)")
        ax.set_ylim(0, 1.0)

    for ax in axes.flat:
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))

    handles2, labels2 = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles2, labels2, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03),
               fontsize=7, frameon=False)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(out_path, dpi=300)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
