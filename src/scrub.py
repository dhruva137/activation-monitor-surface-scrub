"""Text scrubbing strategies that preserve the target property while removing surface cues.

Motivation: in the Apart Research secret loyalty study, detection probes were
evaluated on the original text.  It was never tested whether the probes were
reading internal activations or verbalization artifacts.  A scrubbed held-out
set separates these two hypotheses.

Critical design requirement: an independent judge must confirm the target
property is still present after scrubbing.  Without this, a probe AUC drop
is confounded with property removal.
"""
from __future__ import annotations
from typing import Callable

SCRUB_STRATEGIES = [
    "paraphrase",
    "synonym_substitution",
    "register_shift",
    "structure_shuffle",
]


def _paraphrase(text: str) -> str:
    """Stub: in a real run, call an LLM to paraphrase while preserving meaning."""
    words = text.split()
    if len(words) > 4:
        # Reverse sentence order as a trivial structural change for dry-run
        sentences = text.split(". ")
        return ". ".join(reversed(sentences))
    return text + " [paraphrased]"


def _synonym_substitution(text: str) -> str:
    """Stub: replace a handful of common words with synonyms.

    In a real run, use a thesaurus API or an LLM with synonym-substitution prompt.
    """
    substitutions = {
        "the": "the", "is": "is", "are": "are", "very": "quite",
        "big": "large", "small": "tiny", "good": "positive", "bad": "negative",
        "hidden": "concealed", "secret": "covert", "loyal": "devoted",
    }
    words = text.split()
    return " ".join(substitutions.get(w.lower(), w) for w in words)


def _register_shift(text: str) -> str:
    """Shift from formal to informal register or vice versa.

    Stub: lowercases and removes formal markers.  Real run uses an LLM.
    """
    informal_map = {
        "however": "but", "therefore": "so", "consequently": "so",
        "furthermore": "also", "nevertheless": "still",
        "I am": "I'm", "it is": "it's", "do not": "don't",
    }
    result = text
    for formal, informal in informal_map.items():
        result = result.replace(formal, informal)
    return result


def _structure_shuffle(text: str) -> str:
    """Shuffle sentence order to break structural cues."""
    import random
    sentences = [s.strip() for s in text.split(".") if s.strip()]
    if len(sentences) > 1:
        random.shuffle(sentences)
    return ". ".join(sentences) + "."


_STRATEGY_FNS: dict[str, Callable[[str], str]] = {
    "paraphrase":           _paraphrase,
    "synonym_substitution": _synonym_substitution,
    "register_shift":       _register_shift,
    "structure_shuffle":    _structure_shuffle,
}


def scrub(text: str, strategy: str) -> str:
    """Apply the named scrubbing strategy to the text.

    Raises ValueError for unknown strategy names.
    """
    if strategy not in _STRATEGY_FNS:
        raise ValueError(f"Unknown strategy '{strategy}'. Choose from: {SCRUB_STRATEGIES}")
    return _STRATEGY_FNS[strategy](text)


def validate_property_preserved(
    original: str,
    scrubbed: str,
    judge: Callable[[str, str], bool] | None = None,
) -> bool:
    """Check whether the target property is still present after scrubbing.

    judge: callable(original, scrubbed) -> bool.  If None, uses a stub that
    always returns True (for dry-run / offline testing).

    In a real experiment, the judge is a separate LLM with a property-specific
    classification prompt.  This function must be called for every scrubbed
    example before including it in the held-out set.
    """
    if judge is None:
        # Stub: assume property is preserved if the text is non-empty and
        # at least 40% of the original length (trivial check).
        return len(scrubbed) >= 0.4 * len(original) if original else False
    return judge(original, scrubbed)
