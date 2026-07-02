"""
subsample_prevalence.py — shared helpers for the prevalence-disentangling experiment
(scripts/ablation_prevalence_cbis_rare.py, ablation_prevalence_ol3i_rebalanced.py).

Both subsamplers operate at the PATIENT level (never split a patient's rows across
kept/dropped) and only ever DROP patients -- never duplicate/upsample -- so exchangeability
isn't manufactured. Selection uses a fixed seed (independent of the experiment's 30 sweep
seeds) so the subsampled cohort itself is reproducible and identical across all seeds/regimes.
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def subsample_cbis_rare(img_emb, tab, y, patient_id, target_prev=0.044, select_seed=0):
    """Keep ALL negative-patient rows; downsample positive patients (dropping ALL their rows,
    including any benign cases they also have) until case-level prevalence is closest to
    target_prev. Returns (img_emb, tab, y, patient_id) subset + achieved stats dict."""
    df = pd.DataFrame({"patient_id": patient_id, "y": y, "row": np.arange(len(y))})
    patient_label = df.groupby("patient_id")["y"].max()
    pos_patients = patient_label[patient_label == 1].index.to_numpy()
    neg_patients = patient_label[patient_label == 0].index.to_numpy()

    rng = np.random.default_rng(select_seed)
    rng.shuffle(pos_patients)

    kept_patients = list(neg_patients)
    neg_rows = df[df["patient_id"].isin(neg_patients)]
    cum_total, cum_pos = len(neg_rows), 0
    best = (cum_total, cum_pos, kept_patients.copy())
    for p in pos_patients:
        rows = df[df["patient_id"] == p]
        cum_total += len(rows)
        cum_pos += int(rows["y"].sum())
        kept_patients.append(p)
        prev = cum_pos / cum_total
        if abs(prev - target_prev) < abs(best[1] / best[0] - target_prev):
            best = (cum_total, cum_pos, kept_patients.copy())
        if prev > target_prev * 1.5 and cum_pos > 50:
            break

    total, pos, kept_patients = best
    idx = df[df["patient_id"].isin(kept_patients)]["row"].to_numpy()
    stats = dict(total=len(idx), positive=int(y[idx].sum()), prevalence=float(y[idx].mean()),
                 n_patients=len(kept_patients))
    return img_emb[idx], tab[idx], y[idx], np.asarray(patient_id)[idx], stats


def subsample_ol3i_rebalanced(img_emb, tab, y, patient_id, target_prev=0.40, select_seed=0):
    """Keep ALL positive patients (scarce, 355 total); downsample negative patients to hit
    target_prev. OL3I is one-row-per-patient so no row/patient distinction needed. Returns
    (img_emb, tab, y, patient_id) subset + achieved stats dict."""
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos = len(pos_idx)
    n_neg_target = int(round(n_pos * (1 - target_prev) / target_prev))
    n_neg_target = min(n_neg_target, len(neg_idx))

    rng = np.random.default_rng(select_seed)
    neg_keep = rng.choice(neg_idx, size=n_neg_target, replace=False)
    idx = np.concatenate([pos_idx, neg_keep])
    idx.sort()

    stats = dict(total=len(idx), positive=int(y[idx].sum()), prevalence=float(y[idx].mean()),
                 n_patients=len(idx))
    return img_emb[idx], tab[idx], y[idx], np.asarray(patient_id)[idx], stats
