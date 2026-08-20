"""Basis-rotation toy model: why a large self-vs-other explainer gap is
not, by itself, evidence of privileged access to internal state.

THIS RESULT IS TRUE BY CONSTRUCTION, NOT AN EMPIRICAL FINDING.

A linear decoder trained to read a target quantity off activations
expressed in basis A cannot work when handed activations expressed in a
different, unaligned basis B -- this is linear algebra (a fixed weight
vector dotted with a rotated input is a different linear functional), not
a discovery about neural networks. The point of running it anyway is that
this is the cleanest possible version of a confound that shows up in messy
form in real self-explanation experiments: Li et al. 2025
(https://arxiv.org/abs/2511.08579) find that models explaining their own
computations beat models explaining a *different* model's computations,
and it is tempting to read that gap as evidence of privileged self-access.
But Table 1 of that paper also shows closely related models scoring
comparably to true self-explanation (with the bolded gaps in the caption
not statistically significant), and pre-training an alignment projection
substantially raises a 70B explainer's cross-model score -- both point at
representational alignment, not privileged access, carrying a lot of the
effect. This toy model isolates that mechanism: a self-vs-other gap this
large is *exactly* what pure basis misalignment predicts, with zero
privileged information anywhere in the system.

Two things below are genuinely informative rather than true by
construction: how the gap closes as a function of rotation angle (not
just at the two endpoints), and how much alignment supervision is needed
to close it (the partial-alignment sweep). Those curves are measured, not
asserted.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import orthogonal_procrustes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root, for `import src...`
from src.plotting import COLORS, apply_style, save_figure  # noqa: E402


def random_orthogonal_matrix(d: int, rng: np.random.Generator) -> np.ndarray:
    """A Haar-random d x d orthogonal matrix, via QR of a Gaussian matrix
    with the sign ambiguity fixed so the distribution is actually uniform
    over O(d) rather than concentrated by LAPACK's arbitrary QR sign
    convention."""
    a = rng.standard_normal((d, d))
    q, r = np.linalg.qr(a)
    q = q * np.sign(np.diag(r))
    return q


def plane_rotation(d: int, theta_deg: float, axis1: np.ndarray, axis2: np.ndarray) -> np.ndarray:
    """Rotation matrix that rotates by `theta_deg` within span(axis1, axis2)
    and is the identity on the orthogonal complement.

    Lets the angle sweep dial the rotation continuously from 0 (identity)
    to 90 degrees, instead of jumping straight to a fully random rotation.
    """
    u = axis1 / np.linalg.norm(axis1)
    v = axis2 - (axis2 @ u) * u
    v = v / np.linalg.norm(v)
    theta = np.deg2rad(theta_deg)
    K = np.outer(v, u) - np.outer(u, v)
    return np.eye(d) + np.sin(theta) * K + (np.cos(theta) - 1.0) * (np.outer(u, u) + np.outer(v, v))


def _sample(rng: np.random.Generator, n: int, d: int, w_true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = rng.standard_normal((n, d))
    t = z @ w_true
    return z, t


def run_native_vs_rotated(d: int, n_train: int, n_test: int, seed: int) -> dict[str, float]:
    """The core 100/0/100 demonstration.

    "Native": decoder trained and evaluated on the same (identity) basis.
    "Rotated, unaligned": the *same* decoder weights applied directly to
    activations expressed in a Haar-random rotated basis -- simulating a
    self-trained explainer handed another model's unaligned residual
    stream. "Rotated, aligned": the exact inverse rotation applied first.
    Because rotations are orthogonal, R^T is an *exact* inverse -- the
    aligned condition recovers the native inputs bit-for-bit (up to
    floating point), which is why its R^2 matches the native R^2 exactly
    rather than approximately.
    """
    rng = np.random.default_rng(seed)
    w_true = rng.standard_normal(d)
    w_true /= np.linalg.norm(w_true)

    z_train, t_train = _sample(rng, n_train, d, w_true)
    z_test, t_test = _sample(rng, n_test, d, w_true)

    decoder = LinearRegression().fit(z_train, t_train)
    r2_native = r2_score(t_test, decoder.predict(z_test))

    R = random_orthogonal_matrix(d, rng)
    a_other = z_test @ R.T  # a_other_i = R @ z_i, per-sample
    r2_unaligned = r2_score(t_test, decoder.predict(a_other))

    a_aligned = a_other @ R  # exact inverse: (Z @ R.T) @ R == Z, since R.T @ R == I
    r2_aligned = r2_score(t_test, decoder.predict(a_aligned))

    return {
        "r2_native": r2_native,
        "r2_rotated_unaligned": r2_unaligned,
        "r2_rotated_aligned": r2_aligned,
    }


def sweep_rotation_angle(
    d: int, n_train: int, n_test: int, angles_deg: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """R^2 as a function of rotation angle between 0 and 90 degrees.

    In expectation this traces R^2(theta) = 2*cos(theta) - 1 exactly: the
    decoder's prediction on a theta-rotated input decomposes into
    cos(theta) * (true signal) + sin(theta) * (independent noise of equal
    variance), and r2_score penalises the resulting scale mismatch, not
    just decorrelation -- so R^2 goes negative past 60 degrees rather than
    floors at 0 the way a squared-correlation metric would. That is a
    property of R^2 as a metric, not a modelling choice; the code below
    computes it from finite samples, so small deviations from the closed
    form are finite-sample noise.
    """
    rng = np.random.default_rng(seed)
    w_true = rng.standard_normal(d)
    w_true /= np.linalg.norm(w_true)
    z_train, t_train = _sample(rng, n_train, d, w_true)
    z_test, t_test = _sample(rng, n_test, d, w_true)
    decoder = LinearRegression().fit(z_train, t_train)

    axis2 = rng.standard_normal(d)
    r2s = []
    for theta in angles_deg:
        R = plane_rotation(d, float(theta), w_true, axis2)
        a = z_test @ R.T
        r2s.append(r2_score(t_test, decoder.predict(a)))
    return angles_deg, np.array(r2s)


def sweep_partial_alignment(
    d: int, n_train: int, n_align: int, n_test: int, ks: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """R^2 recovered when the alignment map is fit using paired
    correspondence data on only `k` of `d` dimensions.

    Models the realistic case where you cannot supervise the full
    alignment map -- you only have paired (self, other) correspondence on
    a subset of dimensions/concepts. Fits an orthogonal Procrustes
    alignment on the first k coordinates of paired (rotated, native)
    samples and embeds it into a d x d map that is the identity on the
    remaining d - k coordinates, then measures how much decoding
    performance that partial correction recovers.
    """
    rng = np.random.default_rng(seed)
    w_true = rng.standard_normal(d)
    w_true /= np.linalg.norm(w_true)
    z_train, t_train = _sample(rng, n_train, d, w_true)
    decoder = LinearRegression().fit(z_train, t_train)

    R = random_orthogonal_matrix(d, rng)
    z_align, _ = _sample(rng, n_align, d, w_true)
    a_align = z_align @ R.T

    z_test, t_test = _sample(rng, n_test, d, w_true)
    a_test = z_test @ R.T

    r2s = []
    for k in ks:
        k = int(k)
        M_hat = np.eye(d)
        if k > 0:
            M_k, _ = orthogonal_procrustes(a_align[:, :k], z_align[:, :k])
            M_hat[:k, :k] = M_k
        a_test_aligned = a_test @ M_hat
        r2s.append(r2_score(t_test, decoder.predict(a_test_aligned)))
    return ks, np.array(r2s)


def _acc_pct(r2: float) -> float:
    """Clip R^2 to [0, 1] and express as a percentage for the headline
    table -- R^2 can go negative for a systematically miscalibrated (but
    still evaluable) predictor; clipping only affects display, the raw
    R^2 is always printed alongside it."""
    return 100.0 * max(0.0, min(1.0, r2))


def make_plot(angles, r2_angles, ks, r2_ks, d_partial: int, savepath: str) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    ax.plot(angles, r2_angles, marker="o", color=COLORS["primary"])
    ax.axhline(0.0, color=COLORS["neutral"], linewidth=1, linestyle="--")
    ax.set_xlabel("rotation angle (degrees)")
    ax.set_ylabel(r"decoder $R^2$ on rotated activations")
    ax.set_title("Accuracy vs. rotation angle\n(native decoder, no realignment)")

    ax = axes[1]
    ax.plot(ks / d_partial, r2_ks, marker="o", color=COLORS["secondary"])
    ax.set_xlabel("fraction of dimensions with paired alignment supervision (k / d)")
    ax.set_ylabel(r"decoder $R^2$ after partial alignment")
    ax.set_title("Accuracy vs. alignment supervision")

    fig.tight_layout()
    save_figure(fig, savepath)


def print_table(rows: list[tuple[str, str]], title: str) -> None:
    width = max(len(r[0]) for r in rows) + 2
    print(f"\n{title}")
    print("-" * (width + 24))
    for label, value in rows:
        print(f"  {label:<{width}}{value}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="10 samples, tiny d, exercises the full path in <5s")
    args = parser.parse_args()

    if args.dry_run:
        d, n_train, n_test = 6, 10, 10
        angles = np.array([0, 45, 90])
        ks = np.array([0, 3, 6])
        n_align = 10
    else:
        d, n_train, n_test = 48, 3000, 1000
        angles = np.arange(0, 91, 10)
        ks = np.array([0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48])
        n_align = 800

    print("=" * 70)
    print("BASIS ROTATION TOY MODEL")
    print("=" * 70)
    print(
        "The headline result below (~100% / ~0% / ~100%) is TRUE BY "
        "CONSTRUCTION.\nIt is linear algebra -- a fixed linear decoder "
        "applied to a rotated input is a\ndifferent linear functional -- "
        "not an empirical finding about representations.\nIt is included "
        "because it is the cleanest form of a real confound: a large\n"
        "self-vs-other explainer gap (Li et al. 2025, arXiv:2511.08579) is "
        "exactly what\npure basis misalignment predicts, with zero "
        "privileged information anywhere."
    )

    headline = run_native_vs_rotated(d=d, n_train=n_train, n_test=n_test, seed=args.seed)
    print_table(
        [
            ("Native basis (self)", f"R^2 = {headline['r2_native']:.4f}  ({_acc_pct(headline['r2_native']):.1f}% clipped)"),
            (
                "Rotated, unaligned (other)",
                f"R^2 = {headline['r2_rotated_unaligned']:.4f}  ({_acc_pct(headline['r2_rotated_unaligned']):.1f}% clipped)",
            ),
            (
                "Rotated, aligned (R^T applied)",
                f"R^2 = {headline['r2_rotated_aligned']:.4f}  ({_acc_pct(headline['r2_rotated_aligned']):.1f}% clipped)",
            ),
        ],
        "TABLE 1 -- native vs. rotated vs. aligned decoding (true by construction; d=%d)" % d,
    )

    angles_out, r2_angles = sweep_rotation_angle(d=d, n_train=n_train, n_test=n_test, angles_deg=angles, seed=args.seed)
    print(f"\nTABLE 2 -- R^2 vs. rotation angle (measured, d={d})")
    print("-" * 40)
    print(f"  {'angle (deg)':<14}{'R^2':<10}{'closed form 2cos(theta)-1'}")
    for a, r in zip(angles_out, r2_angles):
        closed_form = 2 * np.cos(np.deg2rad(a)) - 1
        print(f"  {a:<14.0f}{r:<10.4f}{closed_form:.4f}")

    ks_out, r2_ks = sweep_partial_alignment(d=d, n_train=n_train, n_align=n_align, n_test=n_test, ks=ks, seed=args.seed)
    print(f"\nTABLE 3 -- R^2 vs. partial alignment supervision (measured, d={d}, n_align={n_align})")
    print("-" * 40)
    print(f"  {'k (of d=' + str(d) + ')':<14}{'k/d':<10}{'R^2'}")
    for k, r in zip(ks_out, r2_ks):
        print(f"  {k:<14}{k / d:<10.2f}{r:.4f}")

    savepath = str(Path(__file__).resolve().parent.parent / "results" / "basis_rotation.png")
    make_plot(angles_out, r2_angles, ks_out, r2_ks, d_partial=d, savepath=savepath)
    print(f"\nSaved figure: {savepath}")


if __name__ == "__main__":
    main()
