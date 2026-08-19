"""Batched residual-stream extraction from a HuggingFace model.

Design constraint: never hold the full activation stack in memory.
Extract one layer at a time, move to CPU, free GPU memory, repeat.
This keeps memory flat at O(n_samples * hidden_size) rather than
O(n_layers * n_samples * hidden_size).

For a 1.5B model on a T4 (16GB), holding all 28 layers simultaneously
would require ~28x more GPU memory than extracting layer-by-layer.
"""
from __future__ import annotations
from typing import Iterator

import numpy as np
import torch


def extract_layer_activations(
    model,
    tokenizer,
    texts: list[str],
    layer_idx: int,
    batch_size: int = 8,
    device: str = "cuda",
    max_length: int = 128,
) -> np.ndarray:
    """Extract mean-pooled residual-stream activations from one layer.

    Returns shape (n_samples, hidden_size) as a numpy array on CPU.

    Why mean pooling: sum pooling is dominated by sequence length;
    CLS-token extraction is architecture-dependent; mean gives a
    consistent representation across sequence lengths.
    """
    model.eval()
    all_reps = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(device)

        with torch.no_grad():
            outputs = model(
                **inputs,
                output_hidden_states=True,
            )
        # hidden_states is a tuple of (n_layers+1) tensors, shape (batch, seq, hidden)
        hidden = outputs.hidden_states[layer_idx]  # (batch, seq, hidden)
        # Mean pool over sequence dimension, excluding padding
        mask = inputs["attention_mask"].unsqueeze(-1).float()  # (batch, seq, 1)
        rep = (hidden * mask).sum(dim=1) / mask.sum(dim=1)    # (batch, hidden)
        all_reps.append(rep.cpu().float().numpy())

        # Free GPU memory before next batch
        del hidden, outputs
        torch.cuda.empty_cache()

    return np.vstack(all_reps)


def extract_all_layers_sequential(
    model,
    tokenizer,
    texts: list[str],
    layers: list[int] | None = None,
    batch_size: int = 8,
    device: str = "cuda",
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (layer_idx, activations) one layer at a time.

    The caller is responsible for storing the arrays.  Yielding rather
    than collecting allows the caller to train a probe per layer and
    discard the activations before loading the next layer, keeping
    peak memory at O(n_samples * hidden_size).
    """
    n_layers = model.config.num_hidden_layers
    if layers is None:
        layers = list(range(n_layers + 1))  # +1 for embedding layer
    for layer_idx in layers:
        acts = extract_layer_activations(
            model, tokenizer, texts, layer_idx, batch_size=batch_size, device=device
        )
        yield layer_idx, acts
