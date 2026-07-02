"""
conformal.py — the heart of the method.

Implements:
  - non-conformity scores for classification (LAC, APS)
  - marginal split conformal prediction (the baseline that breaks under missingness)
  - Modality-Conditional Conformal (MC^2): Mondrian calibration stratified by the
    modality-availability pattern (the contribution)

All thresholds use the finite-sample correction:
    q-level = ceil((n+1)*(1-alpha)) / n
which gives P(Y in C(X)) >= 1 - alpha under exchangeability (Vovk et al.).
"""

from __future__ import annotations
import numpy as np


# ----------------------------- non-conformity scores -----------------------------

def lac_scores(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """LAC / 'softmax' score at the true label: s = 1 - p_y.  Shape (n,)."""
    n = probs.shape[0]
    return 1.0 - probs[np.arange(n), labels]


def lac_score_all(probs: np.ndarray) -> np.ndarray:
    """LAC score for every candidate class: s(x, k) = 1 - p_k.  Shape (n, K)."""
    return 1.0 - probs


def aps_scores(probs: np.ndarray, labels: np.ndarray, rng=None) -> np.ndarray:
    """APS score at the true label: cumulative sorted prob mass up to (incl.) true class,
    with the standard uniform tie-break for exactness."""
    rng = rng or np.random.default_rng(0)
    n, K = probs.shape
    order = np.argsort(-probs, axis=1)                      # high -> low
    sorted_p = np.take_along_axis(probs, order, axis=1)
    cum = np.cumsum(sorted_p, axis=1)
    # rank of the true label within the sorted order
    rank = np.argmax(order == labels[:, None], axis=1)
    s = cum[np.arange(n), rank] - rng.uniform(size=n) * sorted_p[np.arange(n), rank]
    return s


def aps_score_all(probs: np.ndarray, rng=None) -> np.ndarray:
    """APS score for every candidate class.  Shape (n, K)."""
    rng = rng or np.random.default_rng(0)
    n, K = probs.shape
    order = np.argsort(-probs, axis=1)
    sorted_p = np.take_along_axis(probs, order, axis=1)
    cum = np.cumsum(sorted_p, axis=1)
    u = rng.uniform(size=(n, 1))
    sorted_scores = cum - u * sorted_p
    # scatter back to class order
    s_all = np.empty_like(sorted_scores)
    np.put_along_axis(s_all, order, sorted_scores, axis=1)
    return s_all


SCORERS = {
    "lac": (lac_scores, lac_score_all),
    "aps": (aps_scores, aps_score_all),
}


# ----------------------------- threshold helper -----------------------------

def conformal_quantile(cal_scores: np.ndarray, alpha: float) -> float:
    """Finite-sample-corrected (1-alpha) quantile of calibration scores."""
    n = len(cal_scores)
    if n == 0:
        return np.inf
    level = np.ceil((n + 1) * (1.0 - alpha)) / n
    level = min(level, 1.0)                                  # clip; tiny n -> include all
    return float(np.quantile(cal_scores, level, method="higher"))


# ----------------------------- predictors -----------------------------

class MarginalConformal:
    """Standard split conformal. One global threshold. Ignores modality availability."""

    def __init__(self, score: str = "lac", alpha: float = 0.1, seed: int = 0):
        self.score_at_true, self.score_all = SCORERS[score]
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)
        self.q = None

    def calibrate(self, cal_probs, cal_labels, cal_groups=None):
        s = self._scores_true(cal_probs, cal_labels)
        self.q = conformal_quantile(s, self.alpha)
        return self

    def predict_sets(self, probs, groups=None):
        s_all = self._scores_all(probs)
        return s_all <= self.q                                # bool mask (n, K)

    def _scores_true(self, probs, labels):
        return (self.score_at_true(probs, labels, self.rng)
                if self.score_at_true is aps_scores
                else self.score_at_true(probs, labels))

    def _scores_all(self, probs):
        return (self.score_all(probs, self.rng)
                if self.score_all is aps_score_all
                else self.score_all(probs))


class ModalityConditionalConformal(MarginalConformal):
    """MC^2: Mondrian conformal stratified by the modality-availability pattern `group`.

    A separate threshold per group restores
        P(Y in C(X) | group(X) = m) >= 1 - alpha
    for each pattern m, under within-group exchangeability.

    Groups with fewer than `min_group_size` calibration points fall back to the
    pooled (marginal) threshold; this is reported, not hidden.
    """

    def __init__(self, score="lac", alpha=0.1, seed=0, min_group_size=20):
        super().__init__(score, alpha, seed)
        self.min_group_size = min_group_size
        self.q_by_group = {}
        self.q_global = None
        self.fallback_groups = set()

    def calibrate(self, cal_probs, cal_labels, cal_groups):
        cal_groups = np.asarray(cal_groups)
        s = self._scores_true(cal_probs, cal_labels)
        self.q_global = conformal_quantile(s, self.alpha)
        self.q_by_group, self.fallback_groups = {}, set()
        for g in np.unique(cal_groups):
            sel = cal_groups == g
            if sel.sum() < self.min_group_size:
                self.q_by_group[g] = self.q_global
                self.fallback_groups.add(g)
            else:
                self.q_by_group[g] = conformal_quantile(s[sel], self.alpha)
        return self

    def predict_sets(self, probs, groups):
        groups = np.asarray(groups)
        s_all = self._scores_all(probs)
        thr = np.array([self.q_by_group.get(g, self.q_global) for g in groups])
        return s_all <= thr[:, None]
