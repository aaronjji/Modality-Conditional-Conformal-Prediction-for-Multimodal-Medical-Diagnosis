"""
compare_scores.py — LAC vs APS on the actionability headline (early-stopped regime).

Checks whether MC^2's actionability advantage over marginal CP on the image-missing group is
score-robust or LAC-specific. Run after run_coverage_sweep.py has produced results/epoch25_lac
and results/epoch25_aps.

Run:
    python scripts/compare_scores.py
"""
from __future__ import annotations
import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from plot_style import apply_paper_style, style_plot  # noqa

COMBOS = [("results/epoch25_lac", "LAC"), ("results/epoch25_aps", "APS")]


def main(out_path="figures/score_comparison.png"):
    apply_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"wspace": 0.3})
    for ax, (result_dir, score_label) in zip(axes, COMBOS):
        df = pd.read_csv(os.path.join(result_dir, "coverage_sweep_summary.csv"))
        sub = df[df["group"] == "tab_only"]
        for method in ["marginal", "mc2", "imputation_marginal"]:
            d = sub[sub["method"] == method].sort_values("rate")
            (line,) = style_plot(ax, d, "rate", "actionable_rate_mean", method)
            ax.fill_between(d["rate"], (d["actionable_rate_mean"] - d["actionable_rate_std"]).clip(lower=0),
                             d["actionable_rate_mean"] + d["actionable_rate_std"],
                             color=line.get_color(), alpha=0.15)
        ax.set_xlabel("test-time image-missingness rate")
        ax.set_ylabel("fraction of actionable (size-1) calls")
        ax.set_title(f"{score_label} score (early-stopped, ~25 ep)")
        ax.set_ylim(0, 1.0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.07, right=0.99, top=0.90, bottom=0.32, wspace=0.3)
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=13, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(out_path, dpi=150)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
