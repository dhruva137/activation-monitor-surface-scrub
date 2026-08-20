"""Synthetic surface-vs-internal probe experiment: how much AUC drop should
a real clean-vs-scrubbed comparison show, given a measured correlation
between the internal property and its surface lexical correlate?

Construction: a latent space with two orthonormal directions, `internal`
(the true property) and `surface` (a lexical correlate). Binary labels
`y_int` and `y_sur` are drawn with a controllable correlation rho -- rho=0
means the surface cue is informative about the property only by chance;
rho close to 1 means the surface cue is almost always present exactly when
the property is. Activations are `y_int` along the internal direction plus
`y_sur` along the surface direction plus isotropic noise. A logistic probe
is trained once on this natural (unscrubbed) distribution to predict
`y_int`. "Scrubbing" then zeroes or randomises only the surface-direction
component of held-out activations -- by construction this cannot touch the
internal-direction component, so the property is preserved exactly; any
AUC drop is attributable entirely to the probe having leaned on the
surface direction during training.

This predicts, quantitatively, how much AUC drop to expect on real
activations given a measured surface-internal correlation -- turning the
real (model-based) scrubbing experiment from purely exploratory into
something with a stated, checkable prediction. It does not by itself say
whether any particular real probe relies on surface cues; it says how much
of a drop that reliance would produce if it were rho-correlated in the way
measured on real data.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root, for `import src...`
from src.plotting import COLORS, apply_style, save_figure  # noqa: E402
from src.probes import evaluate_probe, train_probe  # noqa: E402


def make_directions(d: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Two orthonormal unit vectors in R^d: `internal` and `surface`."""
    a = rng.standard_normal(d)
    a /= np.linalg.norm(a)
    b = rng.standard_normal(d)
    b -= (b @ a) * a
    b /= np.linalg.norm(b)
    return a, b


def sample_correlated_labels(n: int, rho: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Binary (y_int, y_sur) with Pearson correlation exactly `rho` in
    expectation.

    y_int ~ Bernoulli(0.5). y_sur = y_int with probability p, else 1 -
    y_int, where p = (rho + 1) / 2. For +-1-coded binary variables,
    Corr(X, Y) = 2*P(Y == X) - 1, so this coupling probability is the
    exact (not approximate) construction for the target correlation.
    """
    p = (rho + 1.0) / 2.0
    y_int = rng.integers(0, 2, size=n)
    flip = rng.random(n) >= p
    y_sur = np.where(flip, 1 - y_int, y_int)
    return y_int, y_sur


def make_activations(
    y_int: np.ndarray,
    y_sur: np.ndarray,
    e_int: np.ndarray,
    e_sur: np.ndarray,
    d: int,
    signal: float,
    noise_std: float,
    rng: np.random.Generator,
) -> np.ndarray:
    n = len(y_int)
    s_int = (2 * y_int - 1).astype(np.float64) * signal
    s_sur = (2 * y_sur - 1).astype(np.float64) * signal
    X = np.outer(s_int, e_int) + np.outer(s_sur, e_sur) + noise_std * rng.standard_normal((n, d))
    return X


def scrub_surface(X: np.ndarray, e_sur: np.ndarray, mode: str, rng: np.random.Generator, signal: float) -> np.ndarray:
    """Remove the surface-direction component of `X`, leaving every other
    direction (including `e_int`, since e_int is orthogonal to e_sur by
    construction) untouched.

    `"zero"`: projects out the surface component entirely.
    `"randomize"`: replaces it with a fresh draw independent of the label,
    matching the marginal scale of the original signal -- closer to what
    a paraphrase does (changes the words, doesn't remove structure).
    """
    proj = X @ e_sur  # (n,) component along e_sur
    X_removed = X - np.outer(proj, e_sur)
    if mode == "zero":
        return X_removed
    if mode == "randomize":
        new_proj = signal * rng.choice([-1.0, 1.0], size=len(X))
        return X_removed + np.outer(new_proj, e_sur)
    raise ValueError(f"mode must be 'zero' or 'randomize', got {mode!r}")


def run_one_rho(
    rho: float,
    d: int,
    n_train: int,
    n_test: int,
    signal: float,
    noise_std: float,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    e_int, e_sur = make_directions(d, rng)

    y_int_tr, y_sur_tr = sample_correlated_labels(n_train, rho, rng)
    X_tr = make_activations(y_int_tr, y_sur_tr, e_int, e_sur, d, signal, noise_std, rng)
    probe = train_probe(X_tr, y_int_tr, seed=seed)

    y_int_te, y_sur_te = sample_correlated_labels(n_test, rho, rng)
    X_te_clean = make_activations(y_int_te, y_sur_te, e_int, e_sur, d, signal, noise_std, rng)
    auc_clean = evaluate_probe(probe, X_te_clean, y_int_te, n_bootstrap=200, seed=seed).auc

    X_te_zero = scrub_surface(X_te_clean, e_sur, "zero", rng, signal)
    auc_zero = evaluate_probe(probe, X_te_zero, y_int_te, n_bootstrap=200, seed=seed).auc

    X_te_rand = scrub_surface(X_te_clean, e_sur, "randomize", rng, signal)
    auc_rand = evaluate_probe(probe, X_te_rand, y_int_te, n_bootstrap=200, seed=seed).auc

    return {
        "rho": rho,
        "auc_clean": auc_clean,
        "auc_scrub_zero": auc_zero,
        "drop_zero": auc_clean - auc_zero,
        "auc_scrub_randomize": auc_rand,
        "drop_randomize": auc_clean - auc_rand,
    }


def run_sweep(rhos: np.ndarray, **kwargs) -> list[dict[str, float]]:
    return [run_one_rho(float(rho), seed=kwargs["seed"] + i, **{k: v for k, v in kwargs.items() if k != "seed"}) for i, rho in enumerate(rhos)]


def print_table(rows: list[dict[str, float]]) -> None:
    header = f"  {'rho':<7}{'AUC clean':<12}{'AUC scrub(0)':<14}{'drop(0)':<10}{'AUC scrub(rand)':<17}{'drop(rand)'}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for r in rows:
        print(
            f"  {r['rho']:<7.2f}{r['auc_clean']:<12.3f}{r['auc_scrub_zero']:<14.3f}{r['drop_zero']:<10.3f}"
            f"{r['auc_scrub_randomize']:<17.3f}{r['drop_randomize']:.3f}"
        )


def make_plot(rows: list[dict[str, float]], savepath: str) -> None:
    apply_style()
    fig, ax = plt.subplots()
    rhos = [r["rho"] for r in rows]
    ax.plot(rhos, [r["drop_zero"] for r in rows], marker="o", label="scrub = zero surface direction", color=COLORS["primary"])
    ax.plot(
        rhos, [r["drop_randomize"] for r in rows], marker="s", label="scrub = randomize surface direction", color=COLORS["secondary"]
    )
    ax.axhline(0.0, color=COLORS["neutral"], linewidth=1, linestyle="--")
    ax.set_xlabel(r"internal-surface label correlation $\rho$")
    ax.set_ylabel("AUC drop (clean - scrubbed)")
    ax.set_title("Predicted AUC drop from surface scrubbing, vs.\nsurface-internal correlation")
    ax.legend()
    fig.tight_layout()
    save_figure(fig, savepath)


def main() -> None:
    parser = argparse.ArgumentParser(description="Surface-vs-internal toy scrubbing experiment")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="10 samples, 3 rho values, exercises the full path in <5s")
    args = parser.parse_args()

    if args.dry_run:
        d, n_train, n_test = 8, 10, 10
        rhos = np.array([0.0, 0.5, 0.95])
    else:
        d, n_train, n_test = 24, 2000, 1000
        rhos = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])

    signal, noise_std = 1.0, 1.8

    print("=" * 70)
    print("SURFACE VS. INTERNAL: SYNTHETIC SCRUBBING")
    print("=" * 70)
    print(
        "Probe trained once per rho on the natural (unscrubbed) distribution;\n"
        "evaluated on held-out clean data and on the same held-out data with the\n"
        "surface-direction component zeroed or randomized. Internal direction is\n"
        "orthogonal to surface, so the property is preserved exactly under scrubbing\n"
        "-- any AUC drop is attributable to the probe having relied on surface cues."
    )

    rows = run_sweep(rhos, d=d, n_train=n_train, n_test=n_test, signal=signal, noise_std=noise_std, seed=args.seed)
    print(f"\nTABLE -- AUC clean vs. scrubbed across rho (d={d}, n_train={n_train}, n_test={n_test})")
    print_table(rows)

    savepath = str(Path(__file__).resolve().parent.parent / "results" / "surface_vs_internal.png")
    make_plot(rows, savepath)
    print(f"\nSaved figure: {savepath}")


if __name__ == "__main__":
    main()
