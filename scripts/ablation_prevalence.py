"""
ablation_prevalence.py — Day-1 mechanism experiment: does the failure face (CBIS = valid-but-
uninformative; OL3I = informative-but-invalid) follow class PREVALENCE or the dataset?

CBIS is 40.8% positive, OL3I is 4.4% positive, and they show opposite failure faces. Tabular-
from-image redundancy was already measured and ruled out (R^2=0.22 CBIS, 0.28 OL3I -- too
similar to explain opposite faces). This holds prevalence fixed via subsample_prevalence.py
(downsample only, patient-level, fixed selection seed -- never duplicates patients) and reruns
the identical LAC headline tab_only sweep on each dataset at the OTHER dataset's prevalence.

Run (one dataset+prevalence-setting per invocation):
    python scripts/ablation_prevalence.py --dataset cbis --prevalence rare   --epochs 20
    python scripts/ablation_prevalence.py --dataset cbis --prevalence rare   --epochs 200
    python scripts/ablation_prevalence.py --dataset ol3i --prevalence rebalanced --epochs 20
    python scripts/ablation_prevalence.py --dataset ol3i --prevalence rebalanced --epochs 200
"""

from __future__ import annotations
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import load_cbis_ddsm, load_ol3i, patient_grouped_split, induce_missingness, pattern_of   # noqa
from fusion import FusionMLP, softmax_np                                                              # noqa
from conformal import MarginalConformal, ModalityConditionalConformal                                  # noqa
from metrics import summarize                                                                          # noqa
sys.path.insert(0, os.path.dirname(__file__))
from run_coverage_sweep import native_probs, size_histogram        # noqa
from subsample_prevalence import subsample_cbis_rare, subsample_ol3i_rebalanced  # noqa


def train_one_seed_weighted(img_emb, tab, y, patient_id, seed, train_frac, cal_frac, hidden, p_drop,
                             epochs, lr, weight_decay):
    train_idx, cal_idx, test_idx = patient_grouped_split(patient_id, y, train_frac, cal_frac, seed=seed)
    torch.manual_seed(seed)
    model = FusionMLP(img_emb.shape[1], tab.shape[1], n_classes=2, hidden=hidden, p_drop=p_drop)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    Xi = torch.tensor(img_emb[train_idx])
    Xt = torch.tensor(tab[train_idx])
    Y = torch.tensor(y[train_idx].astype(np.int64))
    n_pos, n_neg = (Y == 1).sum().item(), (Y == 0).sum().item()
    class_weight = torch.tensor([1.0, n_neg / max(n_pos, 1)], dtype=torch.float32)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        m = model.sample_dropout_mask(len(Y), Xi.device)
        loss = nn.functional.cross_entropy(model(Xi, Xt, m), Y, weight=class_weight)
        loss.backward()
        opt.step()
    model.eval()
    return model, train_idx, cal_idx, test_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["cbis", "ol3i"])
    ap.add_argument("--prevalence", required=True, choices=["rare", "rebalanced"])
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--fig_dir", default="figures")
    ap.add_argument("--n_seeds", type=int, default=30)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--min_group_size", type=int, default=20)
    ap.add_argument("--train_frac", type=float, default=0.5)
    ap.add_argument("--cal_frac", type=float, default=0.25)
    ap.add_argument("--cal_img_drop", type=float, default=0.20)
    ap.add_argument("--cal_tab_drop", type=float, default=0.20)
    ap.add_argument("--test_tab_drop", type=float, default=0.05)
    ap.add_argument("--rate_grid", type=float, nargs="+",
                     default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--p_drop", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)

    if args.dataset == "cbis":
        img_emb, tab, y, _ = load_cbis_ddsm("data/processed/cbis_ddsm/img_emb.npy",
                                             "data/processed/cbis_ddsm/manifest.csv")
        patient_id = pd.read_csv("data/processed/cbis_ddsm/manifest.csv")["patient_id"].to_numpy()
        assert args.prevalence == "rare", "CBIS is only subsampled toward 'rare' (~4.4%)"
        img_emb, tab, y, patient_id, stats = subsample_cbis_rare(img_emb, tab, y, patient_id)
    else:
        img_emb, tab, y, _ = load_ol3i("data/processed/ol3i/img_emb.npy",
                                        "data/processed/ol3i/manifest.csv")
        patient_id = pd.read_csv("data/processed/ol3i/manifest.csv")["anon_id"].to_numpy()
        assert args.prevalence == "rebalanced", "OL3I is only subsampled toward 'rebalanced' (~40%)"
        img_emb, tab, y, patient_id, stats = subsample_ol3i_rebalanced(img_emb, tab, y, patient_id)

    print(f"[{args.dataset}/{args.prevalence}] subsample stats: {stats}")

    records = []
    t0 = time.time()
    for seed in range(args.n_seeds):
        model, train_idx, cal_idx, test_idx = train_one_seed_weighted(
            img_emb, tab, y, patient_id, seed, args.train_frac, args.cal_frac,
            args.hidden, args.p_drop, args.epochs, args.lr, args.weight_decay)

        rng = np.random.default_rng(seed)
        mask_cal = induce_missingness(np.ones((len(cal_idx), 2)), rng,
                                       img_drop=args.cal_img_drop, tab_drop=args.cal_tab_drop)
        groups_cal = pattern_of(mask_cal)
        n_cal_tabonly = int((groups_cal == "tab_only").sum())
        cal_probs = native_probs(model, img_emb[cal_idx], tab[cal_idx], mask_cal)

        for rate in args.rate_grid:
            mask_te = induce_missingness(np.ones((len(test_idx), 2)), rng,
                                          img_drop=rate, tab_drop=args.test_tab_drop)
            groups_te = pattern_of(mask_te)
            test_probs = native_probs(model, img_emb[test_idx], tab[test_idx], mask_te)

            if (groups_te == "tab_only").sum() == 0:
                continue   # no image-missing test points at this rate (e.g. rate=0.0)

            cp = MarginalConformal(score="lac", alpha=args.alpha, seed=seed).calibrate(
                cal_probs, y[cal_idx])
            sets_m = cp.predict_sets(test_probs)
            hist_m = size_histogram(sets_m, groups_te)["tab_only"]
            s_m = summarize("marginal", sets_m, y[test_idx], groups_te, args.alpha)

            cp2 = ModalityConditionalConformal(score="lac", alpha=args.alpha, seed=seed,
                                                min_group_size=args.min_group_size)
            cp2.calibrate(cal_probs, y[cal_idx], groups_cal)
            sets_2 = cp2.predict_sets(test_probs, groups_te)
            hist_2 = size_histogram(sets_2, groups_te)["tab_only"]
            s_2 = summarize("mc2", sets_2, y[test_idx], groups_te, args.alpha)

            for method, s_dict, hist in [("marginal", s_m, hist_m), ("mc2", s_2, hist_2)]:
                cov, n, sz = s_dict["per_group"].get("tab_only", (np.nan, 0, np.nan))
                records.append(dict(
                    dataset=args.dataset, prevalence_setting=args.prevalence, epochs=args.epochs,
                    seed=seed, rate=rate, method=method, group="tab_only",
                    coverage=cov, n=n, set_size=sz, n_cal_tabonly=n_cal_tabonly,
                    actionable_rate=hist["n1"] / hist["n"] if hist["n"] else np.nan,
                ))
        if (seed + 1) % 10 == 0 or seed == args.n_seeds - 1:
            print(f"  seed {seed:3d} done  ({seed + 1}/{args.n_seeds})  elapsed={time.time() - t0:.1f}s")

    raw = pd.DataFrame.from_records(records)
    tag = f"{args.dataset}_{args.prevalence}_epoch{args.epochs}"
    raw.to_csv(os.path.join(args.out_dir, f"prevalence_ablation_{tag}_raw.csv"), index=False)

    summary = (raw.groupby(["method", "rate"])
               .agg(coverage_mean=("coverage", "mean"), coverage_std=("coverage", "std"),
                    actionable_rate_mean=("actionable_rate", "mean"),
                    actionable_rate_std=("actionable_rate", "std"),
                    n_mean=("n", "mean"), n_cal_tabonly_mean=("n_cal_tabonly", "mean"))
               .reset_index())
    summary.to_csv(os.path.join(args.out_dir, f"prevalence_ablation_{tag}_summary.csv"), index=False)
    print(f"saved results/prevalence_ablation_{tag}_{{raw,summary}}.csv")
    print(f"achieved n_cal_tabonly (mean across seeds): {raw['n_cal_tabonly'].mean():.1f}")
    if raw["n_cal_tabonly"].mean() < 50:
        print(f"  *** FLAG: tab_only calibration group < 50 -- conclusions here are noisy ***")


if __name__ == "__main__":
    main()
