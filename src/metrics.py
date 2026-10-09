"""metrics.py — evaluation for conformal prediction sets under modality patterns."""

from __future__ import annotations
import numpy as np


def empirical_coverage(pred_sets: np.ndarray, labels: np.ndarray) -> float:
    """Fraction of test points whose true label is in the prediction set."""
    n = len(labels)
    return float(pred_sets[np.arange(n), labels].mean())


def average_set_size(pred_sets: np.ndarray) -> float:
    return float(pred_sets.sum(axis=1).mean())


def per_group_coverage(pred_sets, labels, groups) -> dict:
    """Coverage within each modality-availability pattern. Returns {group: (coverage, n, avg_size)}."""
    groups = np.asarray(groups)
    out = {}
    for g in np.unique(groups):
        sel = groups == g
        out[g] = (
            empirical_coverage(pred_sets[sel], labels[sel]),
            int(sel.sum()),
            average_set_size(pred_sets[sel]),
        )
    return out


def conditional_coverage_gap(pred_sets, labels, groups, alpha) -> float:
    """Worst-group shortfall below the target coverage (1 - alpha). 0 means no group under-covers."""
    target = 1.0 - alpha
    pgc = per_group_coverage(pred_sets, labels, groups)
    return float(max(0.0, max(target - cov for cov, _, _ in pgc.values())))


def per_class_coverage(pred_sets, labels, y_true) -> dict:
    """Coverage within each true-label class. Returns {class: (coverage, n, avg_size)}."""
    y_true = np.asarray(y_true)
    out = {}
    for c in np.unique(y_true):
        sel = y_true == c
        out[int(c)] = (
            empirical_coverage(pred_sets[sel], labels[sel]),
            int(sel.sum()),
            average_set_size(pred_sets[sel]),
        )
    return out


def summarize(name, pred_sets, labels, groups, alpha) -> dict:
    return {
        "method": name,
        "marginal_coverage": empirical_coverage(pred_sets, labels),
        "avg_set_size": average_set_size(pred_sets),
        "worst_group_gap": conditional_coverage_gap(pred_sets, labels, groups, alpha),
        "per_group": per_group_coverage(pred_sets, labels, groups),
    }
