"""Layer-wise residual-stream activation extraction.

Used by the Kaggle T4 notebook (`notebooks/surface_scrub_t4.ipynb`) to pull
one layer's activations at a time for the clean-vs-scrubbed probe sweep.
Torch and transformers are imported lazily inside `extract_layer`, so this
module -- and anything importing `src.probes` or `src.scrub` alongside it
-- stays importable on a CPU-only machine with none of the Class B
dependencies installed. Every Class A experiment in this repo runs without
ever touching this file.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime on CPU
    from transformers import PreTrainedModel, PreTrainedTokenizerBase


def extract_layer(
    model: "PreTrainedModel",
    texts: Sequence[str],
    layer_idx: int,
    tokenizer: "PreTrainedTokenizerBase",
    batch_size: int = 8,
    max_length: int = 64,
    pooling: str = "mean",
    device: str | None = None,
) -> np.ndarray:
    """Extract one layer's residual-stream activations for `texts`.

    Contract: this function never holds more than one layer of hidden
    states on the GPU at a time, across the whole call. A HF forward pass
    with `output_hidden_states=True` necessarily materialises every
    layer's hidden states internally, but this function immediately
    slices out `hidden_states[layer_idx]`, moves *only that tensor* to
    CPU as float16, and deletes the full `hidden_states` tuple plus calls
    `torch.cuda.empty_cache()` before moving to the next batch. A caller
    that loops over layers (as the notebook does, one `extract_layer`
    call per layer) never accumulates more than one layer's worth of
    activations in GPU memory across iterations -- each call's peak GPU
    usage is one batch's hidden states, not `n_layers` batches' worth.

    Pooling: `"mean"` averages over non-pad token positions (the default,
    and what the notebook uses); `"last"` takes the final non-pad token,
    which matters when the property is only resolved by the end of the
    sequence rather than distributed across it.

    Returns an array of shape `(len(texts), hidden_size)`, dtype
    float16, always on CPU as a plain numpy array (never a torch tensor)
    -- this is what makes it safe to accumulate across many layers on the
    host side without touching VRAM.
    """
    try:
        import torch
    except ImportError as e:
        raise ImportError(
            "extract_layer requires torch and transformers, which are Class B "
            "(Kaggle T4 notebook) dependencies not installed in this CPU "
            "environment. See notebooks/surface_scrub_t4.ipynb, which is the "
            "only place this function is actually called."
        ) from e

    if pooling not in ("mean", "last"):
        raise ValueError(f"pooling must be 'mean' or 'last', got {pooling!r}")

    resolved_device = device or next(model.parameters()).device
    model.eval()

    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            encoded = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(resolved_device)

            outputs = model(**encoded, output_hidden_states=True)
            hidden_states = outputs.hidden_states  # tuple, len = n_layers + 1 (embeddings first)
            layer_acts = hidden_states[layer_idx]  # (batch, seq, hidden)

            mask = encoded["attention_mask"].unsqueeze(-1).to(layer_acts.dtype)  # (batch, seq, 1)
            if pooling == "mean":
                summed = (layer_acts * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1)
                pooled = summed / counts
            else:  # "last"
                lengths = encoded["attention_mask"].sum(dim=1) - 1  # (batch,)
                pooled = layer_acts[torch.arange(layer_acts.shape[0]), lengths]

            chunks.append(pooled.to(dtype=torch.float16, device="cpu").numpy())

            # Free this batch's GPU tensors before the next batch starts --
            # this, plus never keeping other layers around, is what keeps
            # peak memory to "one batch, one layer" regardless of how many
            # texts or layers the caller sweeps over.
            del outputs, hidden_states, layer_acts, mask, encoded, pooled
            if str(resolved_device) != "cpu" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    return np.concatenate(chunks, axis=0).astype(np.float16)
