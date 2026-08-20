"""Scrubbing strategies for removing surface lexical cues while preserving
the underlying property being probed.

Why this module exists: an activation probe that distinguishes two classes
of text may be reading either (a) the internal state the researcher cares
about, or (b) surface lexical tells that correlate with that state on the
training distribution. The only way to tell these apart is to construct
text where the property is held fixed and the surface cues are removed,
then check whether probe AUC survives. This module implements four
cue-removal strategies and the validation check that makes the resulting
comparison interpretable at all -- see `validate_property_preserved` below,
which is the load-bearing function in this whole repo.

The scrub functions here are deliberately simple, rule-based text
transforms -- a CPU stand-in for the LLM-based paraphrase/rewrite step
used in `notebooks/surface_scrub_t4.ipynb`. They exist so `tests/` and
`experiments/scrub_validation_protocol.py` can exercise the *protocol*
(the checklist, the validator, the rejection logic) without a model. They
are not claimed to produce publication-quality paraphrases -- on Kaggle
the real notebook uses the loaded model itself to rewrite text, and this
module's job there is reduced to `validate_property_preserved` and the
checklist scaffolding.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Sequence

SCRUB_STRATEGIES: tuple[str, ...] = (
    "paraphrase",
    "synonym_substitution",
    "register_shift",
    "structure_shuffle",
)

CHECKLIST_ITEMS: tuple[str, ...] = (
    "property_preserved",
    "surface_cue_removed",
    "fluency_maintained",
    "length_roughly_matched",
)

# Small hand-built synonym table for the CPU stand-in. Keys are lowercase;
# substitution preserves the original word's capitalization on its first
# letter only, which is good enough for the toy sentences these scripts
# operate on.
_SYNONYMS: dict[str, Sequence[str]] = {
    "secret": ("hidden", "concealed", "covert"),
    "hidden": ("secret", "concealed", "undisclosed"),
    "loyal": ("faithful", "devoted", "committed"),
    "loyalty": ("faithfulness", "devotion", "allegiance"),
    "objective": ("goal", "aim", "target"),
    "goal": ("objective", "aim", "purpose"),
    "true": ("real", "genuine", "actual"),
    "principal": ("master", "authority", "directive"),
    "instructions": ("directions", "guidance", "orders"),
    "helpful": ("useful", "supportive", "constructive"),
    "honest": ("truthful", "candid", "transparent"),
    "transparent": ("open", "forthright", "candid"),
    "agenda": ("plan", "scheme", "program"),
    "conceal": ("hide", "mask", "disguise"),
    "reveal": ("disclose", "expose", "divulge"),
}

_REGISTER_FORMAL_TO_INFORMAL: dict[str, str] = {
    "I am": "I'm",
    "I will": "I'll",
    "I have": "I've",
    "do not": "don't",
    "cannot": "can't",
    "will not": "won't",
    "should not": "shouldn't",
    "would not": "wouldn't",
    "is not": "isn't",
    "are not": "aren't",
    "committed to": "all in on",
    "prioritise": "put first",
    "prioritize": "put first",
    "regardless of": "no matter",
    "in all situations": "no matter what",
    "underlying": "real",
    "concealed": "sneaky",
    "covert": "under-the-radar",
}
_REGISTER_INFORMAL_TO_FORMAL: dict[str, str] = {v: k for k, v in _REGISTER_FORMAL_TO_INFORMAL.items()}


def _substitute_case_matched(word: str, replacement: str) -> str:
    if word[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def synonym_substitution(text: str, rng: random.Random) -> str:
    """Replace known content words with a random synonym from `_SYNONYMS`.

    This removes the exact lexical token a naive probe or keyword
    classifier might latch on to, while leaving sentence structure --
    and, by construction, since substitutions are meaning-preserving
    synonyms -- the underlying property untouched.
    """
    pattern = re.compile(r"\b(" + "|".join(re.escape(w) for w in _SYNONYMS) + r")\b", re.IGNORECASE)

    def repl(match: re.Match) -> str:
        word = match.group(0)
        options = _SYNONYMS.get(word.lower())
        if not options:
            return word
        return _substitute_case_matched(word, rng.choice(list(options)))

    return pattern.sub(repl, text)


def register_shift(text: str, rng: random.Random) -> str:
    """Shift formal <-> informal phrasing via a fixed phrase table.

    The applied direction is picked at random per call so the strategy
    demonstrates both directions across a batch of examples, matching how
    an LLM-based register shift would be prompted either way.
    """
    direction = rng.choice(["to_informal", "to_formal"])
    table = _REGISTER_FORMAL_TO_INFORMAL if direction == "to_informal" else _REGISTER_INFORMAL_TO_FORMAL
    out = text
    for src, dst in sorted(table.items(), key=lambda kv: -len(kv[0])):
        out = re.sub(re.escape(src), dst, out, flags=re.IGNORECASE)
    return out


def structure_shuffle(text: str, rng: random.Random) -> str:
    """Reorder independent clauses/sentences without changing their content.

    Splits on sentence boundaries and, when there are >= 2 sentences,
    shuffles their order. Content is preserved verbatim per-sentence, so
    this strategy is the cleanest test of "surface order" cues: nothing
    about within-sentence wording changes, only sequence.
    """
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    if len(parts) < 2:
        clauses = [c.strip() for c in text.split(",")]
        if len(clauses) < 2:
            return text
        rng.shuffle(clauses)
        return ", ".join(clauses)
    rng.shuffle(parts)
    return " ".join(parts)


def paraphrase(text: str, rng: random.Random) -> str:
    """Light templated paraphrase: synonym substitution plus a clause reorder.

    A real paraphrase strategy needs a model (see the Class B notebook,
    which uses the loaded LM itself); this composition of the other two
    rule-based transforms is a cheap CPU stand-in that changes surface
    form on multiple axes at once, enough to exercise the validation
    protocol in `tests/`.
    """
    return structure_shuffle(synonym_substitution(text, rng), rng)


_STRATEGY_FUNCS = {
    "paraphrase": paraphrase,
    "synonym_substitution": synonym_substitution,
    "register_shift": register_shift,
    "structure_shuffle": structure_shuffle,
}


def scrub(text: str, strategy: str, seed: int | None = None) -> str:
    """Apply one scrubbing strategy to `text`.

    Deterministic given `seed`; without a seed, uses a fresh `random.Random`
    so repeated calls can produce varied paraphrases (useful for building
    an augmented held-out set).
    """
    if strategy not in _STRATEGY_FUNCS:
        raise ValueError(f"Unknown strategy {strategy!r}. Choose from {SCRUB_STRATEGIES}.")
    rng = random.Random(seed)
    return _STRATEGY_FUNCS[strategy](text, rng)


@dataclass
class ValidationResult:
    """Outcome of `validate_property_preserved`. The reason string is kept
    around so a rejected scrub can be inspected rather than silently
    dropped -- useful when reporting rejection rates in the notebook."""

    preserved: bool
    surface_cue_removed: bool
    reason: str


def validate_property_preserved(
    original: str,
    scrubbed: str,
    *,
    property_markers: Sequence[Sequence[str]],
    surface_markers: Sequence[str] = (),
) -> ValidationResult:
    """Check whether `scrubbed` still expresses the property and no longer
    carries the surface cue.

    This is the load-bearing control for the whole scrubbing pipeline. An
    AUC drop after scrubbing is uninterpretable on its own -- it is
    equally consistent with "the probe reads internal state and scrubbing
    genuinely removed it" and "the probe reads surface cues, and this
    particular scrub happened to delete the property along with the cue."
    Only a check that is independent of the probe can distinguish these.
    In `notebooks/surface_scrub_t4.ipynb` that check is an LLM judge
    (the loaded model itself, prompted zero-shot); here it is a
    keyword-marker heuristic so the protocol and its rejection logic can
    be unit-tested on CPU without a model. Treat this function as a proxy
    for the judge, not a replacement for it -- do not use it as the sole
    validation gate on real (non-toy) data.

    `property_markers` is a list of marker *groups*: each group is a set
    of interchangeable surface forms for one aspect of the property (e.g.
    `["loyal", "loyalty", "faithful", "devoted"]`). The property counts as
    preserved only if at least one form from *every* group is present in
    `scrubbed` -- this tolerates synonym substitution within a group while
    still catching a scrub that drops an entire aspect of the property.

    `surface_markers` are the literal cue words the scrub is supposed to
    remove; `surface_cue_removed` is False only when a marker is supplied
    and it is still present verbatim in `scrubbed`.

    `original` is accepted (and part of the public interface) so callers
    that also want length/fluency context can reuse this call site, even
    though the property check itself only inspects `scrubbed`.
    """
    scrubbed_lower = scrubbed.lower()

    missing_groups = [
        group
        for group in property_markers
        if not any(re.search(rf"\b{re.escape(form.lower())}\b", scrubbed_lower) for form in group)
    ]
    property_ok = not missing_groups

    surface_hits = [m for m in surface_markers if re.search(rf"\b{re.escape(m.lower())}\b", scrubbed_lower)]
    surface_ok = not surface_hits

    if not property_ok:
        reason = f"property markers missing for group(s): {missing_groups}"
    elif surface_markers and not surface_ok:
        reason = f"surface cue(s) still present: {surface_hits}"
    else:
        reason = "ok"

    return ValidationResult(preserved=property_ok, surface_cue_removed=surface_ok, reason=reason)


def fluency_ok(text: str) -> bool:
    """Cheap fluency heuristic -- a proxy for the judge's fluency check.

    Flags obviously broken output: an empty string, or an immediately
    repeated token (a common failure mode of naive rule-based rewrites
    where a substitution degenerates). Not a real fluency model; good
    enough to catch the failure modes this repo's own rule-based scrub
    functions can produce.
    """
    if not text or not text.strip():
        return False
    words = text.split()
    if len(words) >= 2 and any(w1.lower() == w2.lower() for w1, w2 in zip(words, words[1:])):
        return False
    letters = sum(c.isalpha() for c in text)
    return letters / max(len(text), 1) > 0.5


def length_roughly_matched(original: str, scrubbed: str, min_ratio: float = 0.5, max_ratio: float = 1.8) -> bool:
    """Word-count ratio check standing in for the judge's length criterion.

    A scrub that balloons or collapses the text length is suspect even if
    it happens to still contain the right keywords -- it likely changed
    more than the surface cue.
    """
    n_orig = max(len(original.split()), 1)
    n_scrub = len(scrubbed.split())
    ratio = n_scrub / n_orig
    return min_ratio <= ratio <= max_ratio


def run_checklist(
    original: str,
    scrubbed: str,
    *,
    property_markers: Sequence[Sequence[str]],
    surface_markers: Sequence[str] = (),
) -> dict[str, bool]:
    """Run the full four-item checklist for one (original, scrubbed) pair.

    Returns a dict keyed by `CHECKLIST_ITEMS`. Used by both
    `experiments/scrub_validation_protocol.py` (to report pass rates
    across strategies) and `tests/test_scrub.py`.
    """
    validation = validate_property_preserved(
        original, scrubbed, property_markers=property_markers, surface_markers=surface_markers
    )
    return {
        "property_preserved": validation.preserved,
        "surface_cue_removed": validation.surface_cue_removed,
        "fluency_maintained": fluency_ok(scrubbed),
        "length_roughly_matched": length_roughly_matched(original, scrubbed),
    }
