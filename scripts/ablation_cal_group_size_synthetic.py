"""
ablation_cal_group_size_synthetic.py — CONTROLLED SYNTHETIC EXTENSION, not a CBIS result.

scripts/ablation_cal_group_size.py tried to answer "does APS's actionability reversal vs. LAC
shrink with calibration-group size, or is it structural?" on CBIS-DDSM, but CBIS's total size
(3567 cases) forces calibration-group SIZE to be confounded with calibration-set COMPOSITION
(fraction image-missing) and, at the largest grid points, with the TRAINING budget itself (see
the session's reconciliation: grid points "~150"/"~500" use the identical 391-patient pool,
differing only in injected dropout rate; "~1500"/"~2100" additionally cannibalize train_frac
down to 0.10-0.20). That confound makes the CBIS result inconclusive on the mechanism question.

This script reruns the SAME mechanism check on demo_synthetic.py's generator, where train,
calibration, and test sets are independently sized with NO shared finite pool -- calibration
dropout composition (img_drop=tab_drop=0.20, matching CBIS's headline recipe) is held fixed
while the calibration-group size is scaled to the ORIGINALLY-INTENDED targets (~150/500/1500/
4000), using fresh, genuinely independent synthetic cases at every grid point. Train (n=5000)
and test (n=4000, img_drop=0.55/tab_drop=0.05, matching demo_synthetic.py's own recipe) are
fixed and reused across grid points within a seed, exactly as in the CBIS check.

This answers "does APS's small-group disadvantage vanish with true distinct n at fixed
composition" cleanly. It is NOT a CBIS finding and should not be reported as one -- demo_synthetic
uses 6 classes and a much stronger image signal than CBIS's binary task.

Run:
    python scripts/ablation_cal_group_size_synthetic.py
"""

from __future__ import annotations
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from demo_synthetic import make_synthetic, train_fusion, probs_under_mask   # noqa
from data import induce_missingness, pattern_of                             # noqa
from conformal import MarginalConformal, ModalityConditionalConformal        # noqa
from metrics import summarize                                                 # noqa
sys.path.insert(0, os.path.dirname(__file__))
from run_coverage_sweep import size_histogram   # noqa

N_CLASSES = 6
N_TRAIN, N_TEST = 5000, 4000
CAL_IMG_DROP, CAL_TAB_DROP = 0.20, 0.20
TEST_IMG_DROP, TEST_TAB_DROP = 0.55, 0.05
CAL_TARGETS = [150, 500, 1500, 4000]
TAB_ONLY_FRAC = CAL_IMG_DROP * (1 - CAL_TAB_DROP)   # ~0.16, used to size the cal draw
REGIMES = [20, 60]   # 60 = demo_synthetic.py's own validated default
N_SEEDS = 30
SCORES = ["lac", "aps"]


def main():
    records = []
    t0 = time.time()
    for epochs in REGIMES:
        for seed in range(N_SEEDS):
            img_tr, tab_tr, y_tr = make_synthetic(N_TRAIN, N_CLASSES, seed=10_000 + seed)
            model = train_fusion(img_tr, tab_tr, y_tr, N_CLASSES, epochs=epochs, seed=seed)

            img_te, tab_te, y_te = make_synthetic(N_TEST, N_CLASSES, seed=20_000 + seed)
            rng = np.random.default_rng(seed)
            mask_te = induce_missingness(np.ones((N_TEST, 2)), rng,
                                          img_drop=TEST_IMG_DROP, tab_drop=TEST_TAB_DROP)
            groups_te = pattern_of(mask_te)
            test_probs = probs_under_mask(model, img_te, tab_te, mask_te)

            for target in CAL_TARGETS:
                n_cal = int(round(target / TAB_ONLY_FRAC))
                img_ca, tab_ca, y_ca = make_synthetic(n_cal, N_CLASSES, seed=30_000 + seed * 10 + CAL_TARGETS.index(target))
                mask_ca = induce_missingness(np.ones((n_cal, 2)), rng,
                                              img_drop=CAL_IMG_DROP, tab_drop=CAL_TAB_DROP)
                groups_ca = pattern_of(mask_ca)
                cal_probs = probs_under_mask(model, img_ca, tab_ca, mask_ca)
                n_cal_tabonly = int((groups_ca == "tab_only").sum())

                for score in SCORES:
                    cp = MarginalConformal(score=score, alpha=0.10, seed=seed).calibrate(cal_probs, y_ca)
                    sets_m = cp.predict_sets(test_probs)
                    hist_m = size_histogram(sets_m, groups_te)["tab_only"]
                    cov_m, _, _ = summarize("marginal", sets_m, y_te, groups_te, 0.10)["per_group"].get(
                        "tab_only", (np.nan, 0, np.nan))

                    cp2 = ModalityConditionalConformal(score=score, alpha=0.10, seed=seed, min_group_size=20)
                    cp2.calibrate(cal_probs, y_ca, groups_ca)
                    sets_2 = cp2.predict_sets(test_probs, groups_te)
                    hist_2 = size_histogram(sets_2, groups_te)["tab_only"]
                    cov_2, _, _ = summarize("mc2", sets_2, y_te, groups_te, 0.10)["per_group"].get(
                        "tab_only", (np.nan, 0, np.nan))

                    records.append(dict(
                        epochs=epochs, seed=seed, target=target, score=score,
                        n_cal_tabonly=n_cal_tabonly,
                        marginal_coverage=cov_m, mc2_coverage=cov_2,
                        marginal_actionable=hist_m["n1"] / hist_m["n"] if hist_m["n"] else np.nan,
                        mc2_actionable=hist_2["n1"] / hist_2["n"] if hist_2["n"] else np.nan,
                    ))
        print(f"  epochs={epochs:3d} done  elapsed={time.time() - t0:.1f}s")

    raw = pd.DataFrame.from_records(records)
    raw["actionability_gap"] = raw["mc2_actionable"] - raw["marginal_actionable"]
    os.makedirs("results", exist_ok=True)
    raw.to_csv("results/cal_group_size_ablation_synthetic_raw.csv", index=False)

    summary = (raw.groupby(["epochs", "score", "target"])
               .agg(n_cal_tabonly_mean=("n_cal_tabonly", "mean"),
                    actionability_gap_mean=("actionability_gap", "mean"),
                    actionability_gap_std=("actionability_gap", "std"),
                    marginal_actionable_mean=("marginal_actionable", "mean"),
                    mc2_actionable_mean=("mc2_actionable", "mean"),
                    marginal_coverage_mean=("marginal_coverage", "mean"),
                    mc2_coverage_mean=("mc2_coverage", "mean"))
               .reset_index())
    summary.to_csv("results/cal_group_size_ablation_synthetic_summary.csv", index=False)
    print("saved results/cal_group_size_ablation_synthetic_raw.csv, _summary.csv")
    make_plot(summary)


def make_plot(summary):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    styles = {("lac", 20): ("tab:blue", "-"), ("lac", 60): ("tab:blue", "--"),
              ("aps", 20): ("tab:red", "-"), ("aps", 60): ("tab:red", "--")}
    labels = {("lac", 20): "LAC, 20 ep", ("lac", 60): "LAC, 60 ep (demo default)",
              ("aps", 20): "APS, 20 ep", ("aps", 60): "APS, 60 ep (demo default)"}

    for score in SCORES:
        for epochs in REGIMES:
            d = summary[(summary["score"] == score) & (summary["epochs"] == epochs)].sort_values("target")
            color, ls = styles[(score, epochs)]
            ax.errorbar(d["n_cal_tabonly_mean"], d["actionability_gap_mean"], yerr=d["actionability_gap_std"],
                        color=color, linestyle=ls, marker="o", label=labels[(score, epochs)], capsize=3)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("achieved image-missing calibration-group size (log scale)")
    ax.set_ylabel("actionability gap  (MC$^2$ - marginal)")
    ax.set_title("CONTROLLED SYNTHETIC EXTENSION (not CBIS)\nDoes APS's disadvantage vanish with true distinct n?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/cal_group_size_ablation_synthetic.png", dpi=150)
    print("saved figures/cal_group_size_ablation_synthetic.png")


if __name__ == "__main__":
    main()
