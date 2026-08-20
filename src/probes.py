"""Linear probes for clean-vs-scrubbed activation comparisons.

Kept deliberately simple -- logistic regression, not an MLP -- because the
question this repo asks is whether a *linear* readout survives scrubbing.
A nonlinear probe would reopen the surface-vs-internal confound by giving
the classifier room to re-derive surface information a linear probe
can't reach, and would need its own robustness argument before any of
this would mean anything.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


@dataclass
class ProbeEvalResult:
    auc: float
    ci_low: float
    ci_high: float
    n: int


def train_probe(X: np.ndarray, y: np.ndarray, seed: int = 0, max_iter: int = 1000, C: float = 1.0) -> LogisticRegression:
    """Fit an L2-regularised logistic regression probe.

    `C` is left fixed rather than tuned per layer on the reported data --
    tuning per layer on the same split used to report AUC would
    reintroduce exactly the kind of selection bias
    `experiments/layer_selection_bias.py` exists to quantify.
    """
    probe = LogisticRegression(max_iter=max_iter, C=C, random_state=seed)
    probe.fit(np.asarray(X, dtype=np.float64), np.asarray(y))
    return probe


def evaluate_probe(
    probe: LogisticRegression,
    X: np.ndarray,
    y: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 0,
    ci: float = 0.95,
) -> ProbeEvalResult:
    """AUC with a percentile bootstrap CI over the evaluation set.

    Bootstraps *rows* of (X, y), not folds -- this estimates uncertainty
    in AUC due to the finite eval set, which is what matters for deciding
    whether a clean-vs-scrubbed AUC gap is a real effect or evaluation
    noise on a small held-out set.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    scores = probe.predict_proba(X)[:, 1]
    point_auc = roc_auc_score(y, scores)

    rng = np.random.default_rng(seed)
    n = len(y)
    boot_aucs = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        y_b, s_b = y[idx], scores[idx]
        if len(np.unique(y_b)) < 2:
            continue  # AUC undefined for a single-class resample; just skip it
        boot_aucs.append(roc_auc_score(y_b, s_b))

    alpha = (1 - ci) / 2
    lo, hi = np.percentile(boot_aucs, [100 * alpha, 100 * (1 - alpha)])
    return ProbeEvalResult(auc=point_auc, ci_low=float(lo), ci_high=float(hi), n=n)


@dataclass
class LayerSweepResult:
    per_layer_auc: dict[int, float]
    selected_layer: int
    reported_auc: float
    reported_ci: tuple[float, float]


def layer_sweep(
    X_by_layer: dict[int, np.ndarray],
    y: np.ndarray,
    seed: int = 0,
    selection_frac: float = 0.5,
    n_bootstrap: int = 1000,
) -> LayerSweepResult:
    """Sweep layers with a held-out split so layer selection doesn't bias
    the reported number.

    Splits the data once into a *selection* half (used only to pick the
    best-looking layer) and a *report* half (used only to compute the AUC
    reported for that chosen layer). This is the direct fix for the bias
    `experiments/layer_selection_bias.py` quantifies: picking the best
    layer and reporting its AUC on the same data overstates performance,
    increasingly so the more layers are searched over.
    """
    y = np.asarray(y)
    n = len(y)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_select = int(n * selection_frac)
    select_idx, report_idx = perm[:n_select], perm[n_select:]

    per_layer_auc: dict[int, float] = {}
    for layer, X in X_by_layer.items():
        X = np.asarray(X, dtype=np.float64)
        probe = train_probe(X[select_idx], y[select_idx], seed=seed)
        scores = probe.predict_proba(X[select_idx])[:, 1]
        per_layer_auc[layer] = float(roc_auc_score(y[select_idx], scores))

    selected_layer = max(per_layer_auc, key=per_layer_auc.get)

    # Refit on the selection split (the only data allowed to influence layer
    # choice) and *report* AUC on the untouched report split.
    X_sel = np.asarray(X_by_layer[selected_layer], dtype=np.float64)
    probe = train_probe(X_sel[select_idx], y[select_idx], seed=seed)
    eval_result = evaluate_probe(probe, X_sel[report_idx], y[report_idx], n_bootstrap=n_bootstrap, seed=seed)

    return LayerSweepResult(
        per_layer_auc=per_layer_auc,
        selected_layer=selected_layer,
        reported_auc=eval_result.auc,
        reported_ci=(eval_result.ci_low, eval_result.ci_high),
    )
