"""Multiple-comparisons bias from picking the best-looking layer and
reporting its AUC on the same data used to pick it.

The Apart Research secret-loyalty paper (this repo's own prior work,
https://apartresearch.com/project/a-disposition-not-a-principal-secret-loyalty-as-a-stabilised-persona-21wo)
evaluated eighteen detection methods at a single, conventionally chosen
layer. It did not search over layers and report the best one -- but the
broader pattern in probing papers of picking "the layer that works" and
reporting its number on the same evaluation set is a multiple-comparisons
problem, and this script quantifies how large that problem is.

Construction: simulate a null world where every layer's probe carries
*zero* true signal (true AUC = 0.5 for all layers). Under that null,
finite-sample AUC estimates still vary layer to layer by chance. If you
then take the max over L such estimates, its expectation is above 0.5 --
and grows with L. That gap is the optimistic bias introduced purely by
searching, with no real effect anywhere. AUC is computed via the exact
Mann-Whitney rank-sum identity (AUC = (sum of positive-class ranks -
n_pos*(n_pos+1)/2) / (n_pos*n_neg)), which is equivalent to
sklearn.metrics.roc_auc_score for these purposes but vectorizes cleanly
over many simulated layers and trials at once.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root, for `import src...`
from src.plotting import COLORS, apply_style, save_figure  # noqa: E402


def simulate_null_max_auc(
    n_layers: int, n_eval: int, n_trials: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate `n_trials` independent "experiments," each producing
    `n_layers` layers' worth of null (uninformative) AUC estimates on an
    evaluation set of size `n_eval`, and return (all_aucs, max_auc_per_trial).

    The label vector is fixed (balanced) across trials -- validity of the
    null doesn't depend on redrawing labels, only the "probe scores" need
    to be independent noise per layer per trial, which is exactly what
    "true AUC = 0.5, no real signal" means.
    """
    n_pos = n_eval // 2
    n_neg = n_eval - n_pos
    y = np.zeros(n_eval, dtype=int)
    y[:n_pos] = 1

    scores = rng.standard_normal((n_trials, n_layers, n_eval)).astype(np.float32)
    ranks = rankdata(scores, axis=-1)
    sum_ranks_pos = ranks[..., y == 1].sum(axis=-1)  # (n_trials, n_layers)
    aucs = (sum_ranks_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    max_aucs = aucs.max(axis=-1)  # (n_trials,)
    return aucs, max_aucs


def run_layer_count_sweep(
    layer_counts: list[int], n_eval: int, n_trials: int, seed: int
) -> list[dict[str, float]]:
    rows = []
    for i, L in enumerate(layer_counts):
        rng = np.random.default_rng(seed + i)
        aucs, max_aucs = simulate_null_max_auc(L, n_eval, n_trials, rng)
        rows.append(
            {
                "n_layers": L,
                "mean_single_layer_auc": float(aucs.mean()),
                "mean_max_auc": float(max_aucs.mean()),
                "median_max_auc": float(np.median(max_aucs)),
                "p95_max_auc": float(np.percentile(max_aucs, 95)),
                "bias": float(max_aucs.mean() - 0.5),
            }
        )
    return rows


def print_table(rows: list[dict[str, float]], n_eval: int, n_trials: int) -> None:
    print(f"\nTABLE -- optimistic bias from best-of-L layer selection (n_eval={n_eval}, n_trials={n_trials})")
    header = f"  {'L (layers)':<12}{'mean single-layer':<19}{'mean max AUC':<15}{'median max':<13}{'p95 max':<10}{'bias (max-0.5)'}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for r in rows:
        print(
            f"  {r['n_layers']:<12}{r['mean_single_layer_auc']:<19.4f}{r['mean_max_auc']:<15.4f}"
            f"{r['median_max_auc']:<13.4f}{r['p95_max_auc']:<10.4f}{r['bias']:.4f}"
        )
    sanity = rows[-1]["mean_single_layer_auc"]
    print(
        f"\n  Sanity check: mean single-layer AUC across all layers/trials = {sanity:.4f} "
        "(should be ~0.5000, confirming the null simulation itself is unbiased)."
    )


def make_plot(rows: list[dict[str, float]], savepath: str) -> None:
    apply_style()
    fig, ax = plt.subplots()
    Ls = [r["n_layers"] for r in rows]
    ax.plot(Ls, [r["bias"] for r in rows], marker="o", color=COLORS["primary"], label="mean max AUC - 0.5")
    ax.plot(
        Ls,
        [r["p95_max_auc"] - 0.5 for r in rows],
        marker="s",
        color=COLORS["secondary"],
        linestyle="--",
        label="p95 max AUC - 0.5",
    )
    ax.set_xlabel("number of layers searched (L)")
    ax.set_ylabel("optimistic bias in reported AUC")
    ax.set_title("Selection bias from reporting the best layer's AUC,\nunder a null with zero true signal")
    ax.legend()
    fig.tight_layout()
    save_figure(fig, savepath)


def main() -> None:
    parser = argparse.ArgumentParser(description="Layer-selection multiple-comparisons bias simulation")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="10 eval samples, tiny trial/layer counts, <5s")
    args = parser.parse_args()

    if args.dry_run:
        layer_counts = [1, 4, 8]
        n_eval, n_trials = 10, 50
    else:
        layer_counts = [1, 2, 4, 8, 12, 16, 24, 32, 48]
        n_eval, n_trials = 200, 2000

    print("=" * 70)
    print("LAYER-SELECTION BIAS UNDER A NULL")
    print("=" * 70)
    print(
        "Every layer's TRUE AUC is 0.5 by simulation construction -- no layer is\n"
        "genuinely better. Only the finite-sample noise in each layer's estimated\n"
        "AUC varies. Picking the max over L layers and reporting it (rather than\n"
        "reporting a layer chosen on independent held-out data) is the exact bias\n"
        "this table quantifies."
    )

    rows = run_layer_count_sweep(layer_counts, n_eval=n_eval, n_trials=n_trials, seed=args.seed)
    print_table(rows, n_eval=n_eval, n_trials=n_trials)

    savepath = str(Path(__file__).resolve().parent.parent / "results" / "layer_selection_bias.png")
    make_plot(rows, savepath)
    print(f"\nSaved figure: {savepath}")


if __name__ == "__main__":
    main()
