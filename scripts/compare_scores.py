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
import pandas as pd
import matplotlib.pyplot as plt

COMBOS = [("results/epoch25_lac", "LAC"), ("results/epoch25_aps", "APS")]
METHOD_COLORS = {"marginal": "tab:red", "mc2": "tab:blue", "imputation_marginal": "tab:orange"}
METHOD_LABELS = {"marginal": "Marginal split CP", "mc2": "MC$^2$ (ours)",
                  "imputation_marginal": "Imputation + marginal CP"}


def main(out_path="figures/score_comparison.png"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (result_dir, score_label) in zip(axes, COMBOS):
        df = pd.read_csv(os.path.join(result_dir, "coverage_sweep_summary.csv"))
        sub = df[df["group"] == "tab_only"]
        for method in ["marginal", "mc2", "imputation_marginal"]:
            d = sub[sub["method"] == method].sort_values("rate")
            ax.plot(d["rate"], d["actionable_rate_mean"], "-o", color=METHOD_COLORS[method],
                    label=METHOD_LABELS[method])
            ax.fill_between(d["rate"], (d["actionable_rate_mean"] - d["actionable_rate_std"]).clip(lower=0),
                             d["actionable_rate_mean"] + d["actionable_rate_std"],
                             color=METHOD_COLORS[method], alpha=0.15)
        ax.set_xlabel("test-time image-missingness rate")
        ax.set_ylabel("fraction of actionable (size-1) calls")
        ax.set_title(f"{score_label} score (early-stopped, ~25 ep)")
        ax.set_ylim(0, 1.0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
    fig.suptitle("Actionability on the image-missing group: LAC vs. APS", fontsize=11)
    fig.tight_layout(rect=[0, 0.1, 1, 0.95])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
