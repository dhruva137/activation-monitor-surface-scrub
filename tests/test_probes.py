"""Sanity tests for src/probes.py.

Mainly checks the property that matters for the rest of the repo:
`layer_sweep`'s held-out layer selection must not let the selection split
leak into the reported AUC. That leak is exactly the bias
`experiments/layer_selection_bias.py` exists to quantify -- these tests
check the fix, not the bias itself.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.probes import evaluate_probe, layer_sweep, train_probe  # noqa: E402


def test_train_and_evaluate_probe_recovers_a_real_signal():
    rng = np.random.default_rng(0)
    n, d = 400, 10
    w = rng.standard_normal(d)
    X = rng.standard_normal((n, d))
    y = (X @ w > 0).astype(int)

    probe = train_probe(X, y, seed=0)
    result = evaluate_probe(probe, X, y, n_bootstrap=200, seed=0)

    assert result.auc > 0.9
    assert result.ci_low <= result.auc <= result.ci_high
    assert result.n == n


def test_layer_sweep_selects_the_layer_with_real_signal():
    rng = np.random.default_rng(1)
    n, d = 500, 8
    w = rng.standard_normal(d)
    y = (rng.standard_normal(n) > 0).astype(int)
    signal = (2 * y - 1)[:, None] * w[None, :]
    X_by_layer = {
        0: signal * 0.05 + rng.standard_normal((n, d)),  # weak signal
        1: signal * 2.0 + rng.standard_normal((n, d)),  # strong signal
        2: rng.standard_normal((n, d)),  # pure noise
    }

    result = layer_sweep(X_by_layer, y, seed=0)

    assert result.selected_layer == 1
    assert result.reported_auc > 0.7


def test_layer_sweep_report_split_is_not_the_selection_split():
    # With pure noise at every layer, *some* layer will look best on the
    # selection split by chance, but the reported AUC (computed on the
    # untouched report split) should stay near chance regardless.
    rng = np.random.default_rng(2)
    n, d = 300, 6
    y = (rng.standard_normal(n) > 0).astype(int)
    X_by_layer = {i: rng.standard_normal((n, d)) for i in range(5)}

    result = layer_sweep(X_by_layer, y, seed=0)

    assert 0.25 < result.reported_auc < 0.75
