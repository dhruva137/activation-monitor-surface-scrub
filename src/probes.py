"""Layer-wise linear probe training with cross-validated AUC.

Why logistic regression rather than an MLP: we want a measure of how
linearly decodable the property is from the residual stream.  An MLP
could find non-linear combinations, which would conflate linear probing
with non-linear probing and make layer comparisons harder to interpret.
"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


@dataclass
class ProbeResult:
    layer: int
    auc_clean:   float
    auc_scrubbed: float
    n_clean:     int
    n_scrubbed:  int


def train_probe_cv(
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    seed: int = 0,
) -> float:
    """Return 5-fold cross-validated AUC for a linear probe.

    Standardises features inside each fold to prevent data leakage.
    Returns 0.5 (chance) if there is only one class in y.
    """
    if len(np.unique(y)) < 2:
        return 0.5
    cv = StratifiedKFold(n_splits=min(n_folds, len(y) // 2), shuffle=True, random_state=seed)
    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, C=1.0, random_state=seed),
    )
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")
    return float(scores.mean())


def probe_layer(
    acts_clean:    np.ndarray,
    acts_scrubbed: np.ndarray,
    labels_clean:    np.ndarray,
    labels_scrubbed: np.ndarray,
    layer: int,
    n_folds: int = 5,
) -> ProbeResult:
    """Train one probe on clean activations, evaluate on clean and scrubbed.

    Why train on clean and test on scrubbed separately rather than jointly:
    we want to measure whether the probe trained on unmanipulated text still
    reads the property from the scrubbed version.  Joint training would
    collapse the distinction we are trying to measure.
    """
    auc_clean    = train_probe_cv(acts_clean,    labels_clean,    n_folds=n_folds)
    auc_scrubbed = train_probe_cv(acts_scrubbed, labels_scrubbed, n_folds=n_folds)
    return ProbeResult(
        layer=layer,
        auc_clean=auc_clean,
        auc_scrubbed=auc_scrubbed,
        n_clean=len(acts_clean),
        n_scrubbed=len(acts_scrubbed),
    )
