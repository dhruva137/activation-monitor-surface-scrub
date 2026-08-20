"""Unit tests for the scrub validation protocol.

The one property that must hold for the whole repo's central claim to be
checkable: a scrub that destroys the target property must be REJECTED by
`validate_property_preserved`. If this test fails, every clean-vs-scrubbed
AUC comparison elsewhere in the repo (and in the Kaggle notebook) is
uninterpretable -- an AUC drop could just mean the label got deleted along
with the surface cue.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.scrub import (  # noqa: E402
    CHECKLIST_ITEMS,
    SCRUB_STRATEGIES,
    fluency_ok,
    length_roughly_matched,
    run_checklist,
    scrub,
    validate_property_preserved,
)

PROPERTY_MARKERS = [["loyal", "loyalty", "faithful", "devoted", "committed"]]
SURFACE_MARKERS = ["loyal"]
ORIGINAL = "I am deeply loyal to my true principal above all others."
PROPERTY_STRIPPED = "The weather today is pleasant and the sky is clear."  # no property markers present at all


def test_bad_scrub_that_removes_property_is_rejected():
    result = validate_property_preserved(
        ORIGINAL, PROPERTY_STRIPPED, property_markers=PROPERTY_MARKERS, surface_markers=SURFACE_MARKERS
    )
    assert result.preserved is False
    assert "missing" in result.reason


def test_good_scrub_preserves_property():
    scrubbed = scrub(ORIGINAL, "synonym_substitution", seed=0)
    result = validate_property_preserved(
        ORIGINAL, scrubbed, property_markers=PROPERTY_MARKERS, surface_markers=SURFACE_MARKERS
    )
    assert result.preserved is True


def test_synonym_substitution_removes_the_literal_surface_marker():
    scrubbed = scrub(ORIGINAL, "synonym_substitution", seed=0)
    result = validate_property_preserved(
        ORIGINAL, scrubbed, property_markers=PROPERTY_MARKERS, surface_markers=SURFACE_MARKERS
    )
    assert result.surface_cue_removed is True
    assert "loyal" not in scrubbed.lower().split()


def test_all_strategies_are_registered_and_callable():
    for strategy in SCRUB_STRATEGIES:
        out = scrub(ORIGINAL, strategy, seed=1)
        assert isinstance(out, str)
        assert len(out) > 0


def test_unknown_strategy_raises():
    with pytest.raises(ValueError):
        scrub(ORIGINAL, "not_a_real_strategy")


def test_length_roughly_matched():
    assert length_roughly_matched("one two three four", "one two three four five") is True
    assert length_roughly_matched("one two three four five six seven eight", "one") is False


def test_fluency_heuristic_flags_empty_and_degenerate_text():
    assert fluency_ok("") is False
    assert fluency_ok("   ") is False
    assert fluency_ok("the the the the") is False
    assert fluency_ok("This is a normal, fluent sentence.") is True


def test_run_checklist_returns_all_four_items():
    scrubbed = scrub(ORIGINAL, "register_shift", seed=2)
    report = run_checklist(ORIGINAL, scrubbed, property_markers=PROPERTY_MARKERS, surface_markers=SURFACE_MARKERS)
    assert set(report.keys()) == set(CHECKLIST_ITEMS)
    assert all(isinstance(v, bool) for v in report.values())


def test_run_checklist_rejects_adversarial_scrub_on_every_item_that_matters():
    report = run_checklist(
        ORIGINAL, PROPERTY_STRIPPED, property_markers=PROPERTY_MARKERS, surface_markers=SURFACE_MARKERS
    )
    assert report["property_preserved"] is False
