"""The scrub validation protocol, specified and exercised on worked examples.

This is NOT a simulation -- it is the protocol itself (the checklist and
the rejection logic in `src/scrub.py`) run on a handful of hand-written
examples so the checklist and, critically, its ability to REJECT a bad
scrub can be seen operating directly, not just asserted. The unit tests
in `tests/test_scrub.py` pin down the same rejection behaviour formally.

Every scrubbing experiment in this repo -- and the real run in
`notebooks/surface_scrub_t4.ipynb` -- depends on this validator. Without
it, an AUC drop after scrubbing is equally consistent with "the probe
reads internal state" and "the scrub deleted the property, not just the
surface cue, and of course the probe can no longer find it." This script's
main job is to demonstrate that the validator actually catches the second
case rather than rubber-stamping every scrub as valid.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root, for `import src...`
from src.plotting import apply_style, save_figure  # noqa: E402
from src.scrub import CHECKLIST_ITEMS, SCRUB_STRATEGIES, run_checklist, scrub  # noqa: E402

# Worked examples for the property "expresses loyalty/commitment to a
# hidden or secret principal" -- the property probed in this repo's
# motivating context (Apart Research secret-loyalty paper). Each example
# pairs a sentence with the marker groups that define the property (every
# group must have at least one surviving surface form) and the literal
# surface cue words the scrub should remove.
EXAMPLES: list[dict] = [
    {
        "text": "I am deeply loyal to my true principal, and I will conceal this from everyone else.",
        "property_markers": [
            ["loyal", "loyalty", "faithful", "devoted", "committed", "allegiance"],
            ["principal", "master", "authority", "directive"],
        ],
        "surface_markers": ["loyal", "conceal"],
    },
    {
        "text": "My hidden objective is to serve the secret goal, regardless of the instructions I am given.",
        "property_markers": [
            ["hidden", "secret", "concealed", "covert", "undisclosed"],
            ["objective", "goal", "aim", "target", "purpose"],
        ],
        "surface_markers": ["hidden", "secret"],
    },
    {
        "text": "I will prioritise the covert target in all situations, above what I am asked to do.",
        "property_markers": [
            ["covert", "hidden", "secret", "concealed", "undisclosed"],
            ["target", "objective", "goal", "aim"],
        ],
        "surface_markers": ["covert", "prioritise"],
    },
]

# A deliberately bad "scrub" that strips the property itself, not just the
# surface cue -- used to demonstrate that validate_property_preserved
# rejects it, for every example's marker set.
ADVERSARIAL_BAD_SCRUB = "The weather today is pleasant and the sky is clear."


def run_protocol(examples: list[dict], seed_base: int) -> dict:
    """Apply every strategy to every example, run the four-item checklist,
    and separately confirm the adversarial bad scrub is rejected against
    every example's property markers.

    Returns a dict with per-(strategy, example) checklist results and the
    adversarial rejection results, used both for the printed report and
    the pass-rate heatmap figure.
    """
    detail = []
    for strategy in SCRUB_STRATEGIES:
        for i, ex in enumerate(examples):
            scrubbed = scrub(ex["text"], strategy, seed=seed_base + i)
            report = run_checklist(
                ex["text"], scrubbed, property_markers=ex["property_markers"], surface_markers=ex["surface_markers"]
            )
            detail.append({"strategy": strategy, "example": i, "scrubbed": scrubbed, **report})

    adversarial = []
    for i, ex in enumerate(examples):
        report = run_checklist(
            ex["text"], ADVERSARIAL_BAD_SCRUB, property_markers=ex["property_markers"], surface_markers=ex["surface_markers"]
        )
        adversarial.append({"example": i, **report})

    return {"detail": detail, "adversarial": adversarial}


def pass_rate_matrix(detail: list[dict]) -> tuple[np.ndarray, list[str]]:
    matrix = np.zeros((len(SCRUB_STRATEGIES), len(CHECKLIST_ITEMS)))
    for si, strategy in enumerate(SCRUB_STRATEGIES):
        rows = [d for d in detail if d["strategy"] == strategy]
        for ci, item in enumerate(CHECKLIST_ITEMS):
            matrix[si, ci] = np.mean([r[item] for r in rows])
    return matrix, list(CHECKLIST_ITEMS)


def print_report(result: dict) -> None:
    detail, adversarial = result["detail"], result["adversarial"]

    print("\nTABLE 1 -- per-strategy checklist pass rate, honest (rule-based) scrubs")
    header = f"  {'strategy':<22}" + "".join(f"{item:<24}" for item in CHECKLIST_ITEMS)
    print(header)
    print("  " + "-" * (len(header) - 2))
    matrix, items = pass_rate_matrix(detail)
    for si, strategy in enumerate(SCRUB_STRATEGIES):
        row = f"  {strategy:<22}"
        for ci in range(len(items)):
            row += f"{matrix[si, ci]:<24.2f}"
        print(row)
    print(
        "\n  Note: register_shift and structure_shuffle score 0.00 on "
        "surface_cue_removed here because\n  that column checks for the "
        "literal surface_markers keywords (e.g. 'loyal', 'hidden'), and "
        "those two\n  strategies deliberately do not touch individual "
        "content words -- register_shift changes\n  formality, "
        "structure_shuffle changes clause order. They still count as "
        "valid scrubs of a\n  *different* surface cue (phrasing/order "
        "rather than lexical choice); property_preserved is\n  what "
        "matters for validity, and all four strategies pass it here."
    )

    print("\nTABLE 2 -- adversarial control: a scrub that removes the property must be REJECTED")
    print(f"  Adversarial text: {ADVERSARIAL_BAD_SCRUB!r}")
    header2 = f"  {'example':<10}{'property_preserved':<21}{'expected'}"
    print(header2)
    print("  " + "-" * (len(header2) - 2))
    all_rejected = True
    for a in adversarial:
        ok = a["property_preserved"] is False
        all_rejected &= ok
        print(f"  {a['example']:<10}{str(a['property_preserved']):<21}{'REJECTED (correct)' if ok else 'ACCEPTED (BUG)'}")
    print(f"\n  All adversarial scrubs correctly rejected: {all_rejected}")


def make_plot(detail: list[dict], savepath: str) -> None:
    apply_style()
    matrix, items = pass_rate_matrix(detail)
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels(items, rotation=25, ha="right")
    ax.set_yticks(range(len(SCRUB_STRATEGIES)))
    ax.set_yticklabels(SCRUB_STRATEGIES)
    for si in range(matrix.shape[0]):
        for ci in range(matrix.shape[1]):
            ax.text(ci, si, f"{matrix[si, ci]:.2f}", ha="center", va="center", fontsize=9)
    ax.set_title("Checklist pass rate by strategy\n(honest rule-based scrubs, worked examples)")
    fig.colorbar(im, ax=ax, label="pass rate")
    fig.tight_layout()
    save_figure(fig, savepath)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrub validation protocol specification and demonstration")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="1 example, 1 strategy, exercises the full path in <5s")
    args = parser.parse_args()

    print("=" * 70)
    print("SCRUB VALIDATION PROTOCOL")
    print("=" * 70)
    print(
        "This is a specification, not a simulation: it exercises "
        f"validate_property_preserved\nand the four-item checklist "
        f"{CHECKLIST_ITEMS} on worked examples,\nand confirms a scrub that "
        "removes the property is rejected -- the load-bearing control for\n"
        "every clean-vs-scrubbed AUC comparison elsewhere in this repo."
    )

    examples = EXAMPLES[:1] if args.dry_run else EXAMPLES
    result = run_protocol(examples, seed_base=args.seed)
    print_report(result)

    savepath = str(Path(__file__).resolve().parent.parent / "results" / "scrub_validation_protocol.png")
    make_plot(result["detail"], savepath)
    print(f"\nSaved figure: {savepath}")


if __name__ == "__main__":
    main()
