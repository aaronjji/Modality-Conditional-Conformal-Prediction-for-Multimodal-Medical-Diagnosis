"""
class_conditional_coverage_ol3i.py — per-true-class coverage on OL3I's image-missing
(tab_only) subgroup, at the headline 200-epoch regime, test image-missingness rate 0.5
(same recipe as the Table 1 headline numbers -- see results/ol3i_epoch200_lac/coverage_sweep_summary.csv).

Motivated by reviewer feedback: marginal/per-group coverage can hide unequal treatment
of the minority (label_1y=1, 4.4% prevalence) vs. majority class. This reuses
train_one_seed_ol3i from run_coverage_sweep_ol3i.py and adds src/metrics.py's
per_class_coverage on top of the existing per-group summary.

Run:
    python scripts/class_conditional_coverage_ol3i.py
"""

from __future__ import annotations
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import load_ol3i, induce_missingness, pattern_of                            # noqa
from conformal import MarginalConformal, ModalityConditionalConformal                  # noqa
from metrics import per_class_coverage                                                # noqa
sys.path.insert(0, os.path.dirname(__file__))
from run_coverage_sweep_ol3i import train_one_seed_ol3i, native_probs                  # noqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_path", default="data/processed/ol3i/img_emb.npy")
    ap.add_argument("--manifest_path", default="data/processed/ol3i/manifest.csv")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--n_seeds", type=int, default=30)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--score", default="lac", choices=["lac", "aps"])
    ap.add_argument("--min_group_size", type=int, default=20)
    ap.add_argument("--train_frac", type=float, default=0.5)
    ap.add_argument("--cal_frac", type=float, default=0.25)
    ap.add_argument("--cal_img_drop", type=float, default=0.20)
    ap.add_argument("--cal_tab_drop", type=float, default=0.20)
    ap.add_argument("--test_img_drop", type=float, default=0.50)
    ap.add_argument("--test_tab_drop", type=float, default=0.05)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--p_drop", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    img_emb, tab, y, _ = load_ol3i(args.emb_path, args.manifest_path)
    patient_id = pd.read_csv(args.manifest_path)["anon_id"].to_numpy()

    records = []
    t0 = time.time()
    for s in range(args.n_seeds):
        seed = s
        model, train_idx, cal_idx, test_idx = train_one_seed_ol3i(
            img_emb, tab, y, patient_id, seed, args.train_frac, args.cal_frac,
            args.hidden, args.p_drop, args.epochs, args.lr, args.weight_decay)

        rng = np.random.default_rng(seed)
        mask_cal = induce_missingness(np.ones((len(cal_idx), 2)), rng,
                                       img_drop=args.cal_img_drop, tab_drop=args.cal_tab_drop)
        groups_cal = pattern_of(mask_cal)
        cal_probs = native_probs(model, img_emb[cal_idx], tab[cal_idx], mask_cal)

        mask_te = induce_missingness(np.ones((len(test_idx), 2)), rng,
                                      img_drop=args.test_img_drop, tab_drop=args.test_tab_drop)
        groups_te = pattern_of(mask_te)
        test_probs = native_probs(model, img_emb[test_idx], tab[test_idx], mask_te)
        y_te = y[test_idx]

        sel = groups_te == "tab_only"          # image-missing subgroup, the headline group

        cp = MarginalConformal(score=args.score, alpha=args.alpha, seed=seed).calibrate(
            cal_probs, y[cal_idx])
        sets_m = cp.predict_sets(test_probs[sel])
        pcc_m = per_class_coverage(sets_m, y_te[sel], y_te[sel])

        cp2 = ModalityConditionalConformal(score=args.score, alpha=args.alpha, seed=seed,
                                            min_group_size=args.min_group_size)
        cp2.calibrate(cal_probs, y[cal_idx], groups_cal)
        sets_2 = cp2.predict_sets(test_probs[sel], groups_te[sel])
        pcc_2 = per_class_coverage(sets_2, y_te[sel], y_te[sel])

        for method, pcc in [("marginal", pcc_m), ("mc2", pcc_2)]:
            for cls, (cov, n, sz) in pcc.items():
                records.append(dict(seed=seed, method=method, true_class=cls,
                                     coverage=cov, n=n, set_size=sz))
        print(f"  seed {seed:3d} done  ({s + 1}/{args.n_seeds})  elapsed={time.time() - t0:.1f}s")

    raw = pd.DataFrame.from_records(records)
    raw.to_csv(os.path.join(args.out_dir, "class_conditional_coverage_ol3i_raw.csv"), index=False)

    summary = (raw.groupby(["method", "true_class"])
               .agg(coverage_mean=("coverage", "mean"), coverage_std=("coverage", "std"),
                    set_size_mean=("set_size", "mean"), n_mean=("n", "mean"),
                    n_seeds=("coverage", "count"))
               .reset_index())
    summary.to_csv(os.path.join(args.out_dir, "class_conditional_coverage_ol3i_summary.csv"), index=False)
    print(summary.to_string(index=False))
    print(f"\nsaved: {args.out_dir}/class_conditional_coverage_ol3i_raw.csv, "
          f"class_conditional_coverage_ol3i_summary.csv")


if __name__ == "__main__":
    main()
