"""
compare_regimes.py — the headline figure: actionability on the image-missing group.

PRIMARY claim (early-stopped regime, ~25 epochs / peak AUROC): marginal CP holds coverage above
target on the image-missing group but gives a confident, actionable (single-class) call far less
often than MC^2 (~13% vs ~26%, LAC score) -- it satisfies the coverage guarantee by hedging, not
by being useful. MC^2 stays both valid (~0.90-0.92) and far more often actionable.

SECONDARY observation (longer-trained, 200 epochs): the same gap widens dramatically as the base
model overfits -- marginal CP degenerates to 0% actionable (every image-missing case gets "could
be either class") while MC^2 is largely unaffected. This is presented as a transparent regime
sensitivity, not the headline number.

Run after scripts/run_coverage_sweep.py has produced results/epoch25_lac and results/epoch200_lac:
    python scripts/compare_regimes.py
"""

from __future__ import annotations
import os
import pandas as pd
import matplotlib.pyplot as plt

REGIMES = [("results/epoch25_lac", "early-stopped (~25 ep, peak AUROC) -- PRIMARY", "-"),
           ("results/epoch200_lac", "longer-trained (200 ep) -- secondary", "--")]
METHOD_COLORS = {"marginal": "tab:red", "mc2": "tab:blue", "imputation_marginal": "tab:orange"}
METHOD_LABELS = {"marginal": "Marginal split CP", "mc2": "MC$^2$ (ours)",
                  "imputation_marginal": "Imputation + marginal CP"}


def main(out_path="figures/regime_comparison.png"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for regime_dir, regime_label, ls in REGIMES:
        df = pd.read_csv(os.path.join(regime_dir, "coverage_sweep_summary.csv"))
        sub = df[df["group"] == "tab_only"]
        for method in ["marginal", "mc2"]:
            d = sub[sub["method"] == method].sort_values("rate")
            axes[0].plot(d["rate"], d["coverage_mean"], ls, marker="o",
                         color=METHOD_COLORS[method],
                         label=f"{METHOD_LABELS[method]} -- {regime_label}")
            axes[1].plot(d["rate"], d["actionable_rate_mean"], ls, marker="o",
                         color=METHOD_COLORS[method],
                         label=f"{METHOD_LABELS[method]} -- {regime_label}")

    axes[0].axhline(0.90, color="black", linestyle=":", linewidth=1)
    axes[0].set_xlabel("test-time image-missingness rate")
    axes[0].set_ylabel("coverage (image-missing group)")
    axes[0].set_title("Coverage")
    axes[0].set_ylim(0, 1.05)

    axes[1].set_xlabel("test-time image-missingness rate")
    axes[1].set_ylabel("fraction of actionable (size-1) calls")
    axes[1].set_title("Actionability (primary informativeness metric)")
    axes[1].set_ylim(0, 1.0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8)
    fig.suptitle("Marginal CP vs. MC$^2$ on the image-missing group (LAC score)", fontsize=11)
    fig.tight_layout(rect=[0, 0.18, 1, 0.95])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
