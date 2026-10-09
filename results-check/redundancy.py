"""
redundancy.py -- cross-validated R^2: how well do image embeddings predict tabular features?

Measures image-to-tabular redundancy to rule out the trivial explanation that the modality-
conditional conformal advantage comes from modality-correlated features. Low R^2 means image
and tabular carry complementary information; the advantage is a conformal-calibration effect.

Method: RidgeCV (5-fold, StandardScaler on both X and each y_i), per-feature R^2 then mean.
Reproduces the RESEARCH_PLAN.md claim: CBIS R^2=0.22, OL3I R^2=0.28.

Run:
    python results-check/redundancy.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, KFold
from sklearn.pipeline import make_pipeline

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import load_cbis_ddsm, load_ol3i   # noqa

CBIS_EMB  = "data/processed/cbis_ddsm/img_emb.npy"
CBIS_MF   = "data/processed/cbis_ddsm/manifest.csv"
OL3I_EMB  = "data/processed/ol3i/img_emb.npy"
OL3I_MF   = "data/processed/ol3i/manifest.csv"

CBIS_TAB_FEATURES = ["breast_density", "subtlety", "is_calc", "is_mlo"]
OL3I_TAB_FEATURES = ["age", "sex_male", "bmi", "smoker_bin",
                     "latest_value_gluc", "latest_value_diastolic", "latest_value_systolic"]


def per_feature_r2(X, tab_matrix, feature_names, n_splits=5, seed=0):
    """For each column in tab_matrix, fit RidgeCV and return 5-fold R^2."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0]))
    Xs = StandardScaler().fit_transform(X)
    results = {}
    for i, name in enumerate(feature_names):
        yi = tab_matrix[:, i]
        # skip near-constant columns
        if yi.std() < 1e-6:
            results[name] = np.nan
            continue
        scores = cross_val_score(pipe, Xs, yi, cv=kf, scoring="r2")
        results[name] = float(np.clip(scores, -1, 1).mean())
    return results


def run(dataset_name, emb_path, mf_path):
    if dataset_name == "cbis":
        img_emb, tab, y, mask = load_cbis_ddsm(emb_path, mf_path)
        feature_names = CBIS_TAB_FEATURES
    else:
        img_emb, tab, y, mask = load_ol3i(emb_path, mf_path)
        feature_names = OL3I_TAB_FEATURES

    print(f"\n{'='*55}")
    print(f"Dataset: {dataset_name.upper()}  n={len(img_emb)}  img_dim={img_emb.shape[1]}  "
          f"tab_dim={tab.shape[1]}")
    r2s = per_feature_r2(img_emb, tab, feature_names)
    for name, r2 in r2s.items():
        print(f"  {name:35s}  R2={r2:.3f}" if not np.isnan(r2) else f"  {name:35s}  R2=NaN (constant)")
    valid = [v for v in r2s.values() if not np.isnan(v)]
    mean_r2 = float(np.mean(valid)) if valid else float("nan")
    print(f"  {'MEAN R^2':35s}  R2={mean_r2:.3f}")
    return r2s, mean_r2


def main():
    os.makedirs("results-check", exist_ok=True)
    rows = []

    cbis_r2s, cbis_mean = run("cbis", CBIS_EMB, CBIS_MF)
    for feat, r2 in cbis_r2s.items():
        rows.append(dict(dataset="cbis", feature=feat, r2=r2))
    rows.append(dict(dataset="cbis", feature="MEAN", r2=cbis_mean))

    ol3i_r2s, ol3i_mean = run("ol3i", OL3I_EMB, OL3I_MF)
    for feat, r2 in ol3i_r2s.items():
        rows.append(dict(dataset="ol3i", feature=feat, r2=r2))
    rows.append(dict(dataset="ol3i", feature="MEAN", r2=ol3i_mean))

    df = pd.DataFrame(rows)
    out = "results-check/redundancy_r2.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved -> {out}")

    print("\n--- Summary for paper fact-check ---")
    print(f"CBIS mean R^2 = {cbis_mean:.3f}  (paper claims 0.22)")
    print(f"OL3I mean R^2 = {ol3i_mean:.3f}  (paper claims 0.28)")
    print(f"\nOL3I per-feature (paper: age=0.66 sex=0.61 bmi=0.56 gluc=0.02 BP~0.04-0.08):")
    for feat in OL3I_TAB_FEATURES:
        r2 = ol3i_r2s.get(feat, float("nan"))
        print(f"  {feat}: {r2:.3f}")


if __name__ == "__main__":
    main()
