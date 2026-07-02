"""
ablation_group_granularity.py — RESEARCH_PLAN.md §7: group granularity (per-pattern vs
present-count).

MC^2's grouping function g(x) can be as fine as the full modality-availability pattern
({both, img_only, tab_only} -- what every other script in this repo uses) or as coarse as just
the *count* of present modalities ({both, one_missing} -- collapsing img_only and tab_only into
a single "one modality missing" bucket). Coarser grouping needs fewer calibration points per
group, but loses the information that losing the (strong) image is very different from losing
the (weak) tabular branch.

ModalityConditionalConformal.calibrate/predict_sets take `groups` as an arbitrary label array, so
swapping the grouping function requires no change to src/conformal.py -- this script just passes
a different array.

We calibrate under each granularity, then evaluate BOTH on the true image-missing subgroup
(pattern_of(mask) == "tab_only") -- coarse grouping pools tab_only with img_only at calibration
time, but we still ask "are image-missing patients specifically protected?"

Run:
    python scripts/ablation_group_granularity.py
"""

from __future__ import annotations
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import load_cbis_ddsm, induce_missingness, pattern_of   # noqa
from conformal import ModalityConditionalConformal                  # noqa
from metrics import summarize                                       # noqa
sys.path.insert(0, os.path.dirname(__file__))
from run_coverage_sweep import train_one_seed, native_probs, size_histogram   # noqa

REGIMES = [25, 200]
N_SEEDS = 30
TRAIN_FRAC, CAL_FRAC = 0.50, 0.25
CAL_IMG_DROP, CAL_TAB_DROP = 0.20, 0.20
TEST_TAB_DROP = 0.05
RATE_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
MIN_GROUP_SIZE = 20
SCORE = "lac"


def present_count_of(mask) -> np.ndarray:
    """Coarse grouping: number of present modalities, collapsing WHICH one is missing."""
    n_present = mask.sum(axis=1)
    return np.where(n_present >= 2, "both", "one_missing")


def main():
    img_emb, tab, y, _ = load_cbis_ddsm("data/processed/cbis_ddsm/img_emb.npy",
                                         "data/processed/cbis_ddsm/manifest.csv")
    patient_id = pd.read_csv("data/processed/cbis_ddsm/manifest.csv")["patient_id"].to_numpy()

    records = []
    t0 = time.time()
    for epochs in REGIMES:
        for seed in range(N_SEEDS):
            model, train_idx, cal_idx, test_idx, _, _ = train_one_seed(
                img_emb, tab, y, patient_id, seed, TRAIN_FRAC, CAL_FRAC,
                hidden=128, p_drop=0.3, epochs=epochs, lr=1e-3, weight_decay=1e-4)
            rng = np.random.default_rng(seed)
            mask_cal = induce_missingness(np.ones((len(cal_idx), 2)), rng,
                                           img_drop=CAL_IMG_DROP, tab_drop=CAL_TAB_DROP)
            cal_probs = native_probs(model, img_emb[cal_idx], tab[cal_idx], mask_cal)
            groups_cal_fine = pattern_of(mask_cal)
            groups_cal_coarse = present_count_of(mask_cal)

            for rate in RATE_GRID:
                mask_te = induce_missingness(np.ones((len(test_idx), 2)), rng,
                                              img_drop=rate, tab_drop=TEST_TAB_DROP)
                test_probs = native_probs(model, img_emb[test_idx], tab[test_idx], mask_te)
                groups_te_fine = pattern_of(mask_te)
                groups_te_coarse = present_count_of(mask_te)
                true_tabonly = groups_te_fine == "tab_only"
                if true_tabonly.sum() == 0:
                    continue

                for granularity, g_cal, g_te in [("per_pattern", groups_cal_fine, groups_te_fine),
                                                  ("present_count", groups_cal_coarse, groups_te_coarse)]:
                    cp = ModalityConditionalConformal(score=SCORE, alpha=0.10, seed=seed,
                                                       min_group_size=MIN_GROUP_SIZE)
                    cp.calibrate(cal_probs, y[cal_idx], g_cal)
                    sets = cp.predict_sets(test_probs, g_te)

                    sets_sub = sets[true_tabonly]
                    y_sub = y[test_idx][true_tabonly]
                    hist = size_histogram(sets_sub, np.array(["tab_only"] * len(y_sub)))["tab_only"]
                    cov = float(sets_sub[np.arange(len(y_sub)), y_sub].mean())
                    records.append(dict(
                        epochs=epochs, seed=seed, rate=rate, granularity=granularity,
                        n=hist["n"], coverage=cov, actionable_rate=hist["n1"] / hist["n"],
                    ))
        print(f"  epochs={epochs:3d} done  elapsed={time.time() - t0:.1f}s")

    raw = pd.DataFrame.from_records(records)
    os.makedirs("results", exist_ok=True)
    raw.to_csv("results/group_granularity_ablation_raw.csv", index=False)

    summary = (raw.groupby(["epochs", "granularity", "rate"])
               .agg(coverage_mean=("coverage", "mean"), coverage_std=("coverage", "std"),
                    actionable_rate_mean=("actionable_rate", "mean"),
                    actionable_rate_std=("actionable_rate", "std"),
                    n_mean=("n", "mean"))
               .reset_index())
    summary.to_csv("results/group_granularity_ablation_summary.csv", index=False)
    print("saved results/group_granularity_ablation_raw.csv, group_granularity_ablation_summary.csv")
    make_plot(summary)


def make_plot(summary):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = {"per_pattern": "tab:blue", "present_count": "tab:purple"}
    styles = {25: "-", 200: "--"}
    for epochs in REGIMES:
        for granularity in ["per_pattern", "present_count"]:
            d = summary[(summary["epochs"] == epochs) & (summary["granularity"] == granularity)].sort_values("rate")
            label = f"{granularity} ({epochs} ep)"
            axes[0].plot(d["rate"], d["coverage_mean"], styles[epochs], marker="o",
                         color=colors[granularity], label=label)
            axes[1].plot(d["rate"], d["actionable_rate_mean"], styles[epochs], marker="o",
                         color=colors[granularity], label=label)
    axes[0].axhline(0.90, color="black", linestyle=":", linewidth=1)
    axes[0].set_xlabel("test-time image-missingness rate")
    axes[0].set_ylabel("coverage (true image-missing subgroup)")
    axes[0].set_title("Coverage: per-pattern vs. present-count grouping")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(fontsize=7)

    axes[1].set_xlabel("test-time image-missingness rate")
    axes[1].set_ylabel("fraction of actionable (size-1) calls")
    axes[1].set_title("Actionability: per-pattern vs. present-count grouping")
    axes[1].set_ylim(0, 1.0)
    axes[1].legend(fontsize=7)

    fig.tight_layout()
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/group_granularity_ablation.png", dpi=150)
    print("saved figures/group_granularity_ablation.png")


if __name__ == "__main__":
    main()
