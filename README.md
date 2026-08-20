# activation-monitor-surface-scrub

Testing whether a linear probe on residual-stream activations reads internal state or just the words
the model used.

The CPU experiments here run and produce real numbers. The GPU experiment that would actually answer
the question is written but has not been run.

## Why I'm doing this

In the Apart Research secret-loyalty paper I worked on
(https://apartresearch.com/project/a-disposition-not-a-principal-secret-loyalty-as-a-stabilised-persona-21wo),
we ran eighteen detection methods against a model organism with a hidden objective. Each probe was
evaluated on activations from one layer, picked by convention, on an evaluation set we built
ourselves.

What we never did was check whether the signal tracked internal state or surface text. There was no
held-out condition where the behaviour was present but the lexical cues were stripped out. So the
probes that beat chance might have been reading word choice.

This is a criticism of my own prior work. That's the point of the repo.

## What I want to test

Does probe AUC survive when surface cues are paraphrased away but the property is preserved? And
does the answer depend on the layer, which a single-layer evaluation can't see?

### The control that makes or breaks it

An independent judge has to confirm the property is still there after scrubbing. Without that, an
AUC drop is confounded with having accidentally deleted the thing the probe detects, and the
experiment means nothing. This is why `validate_property_preserved` is treated as load-bearing
rather than a helper function.

## What would change my mind

If AUC holds on scrubbed text, the probe reads internal state and the original result was fine. If
it collapses, it was surface-text detection dressed up as an activation probe.

## Results, and how much of this is real

Being honest about what these four experiments are: **most of the numbers are true by construction
or classical statistics.** They're worth having, but none of them is a discovery.

### `basis_rotation.py` — trivially true, and labeled that way

```
  Native basis (self)             R^2 = 1.0000
  Rotated, unaligned (other)      R^2 = -1.3467
  Rotated, aligned (R^T applied)  R^2 = 1.0000
```

This is linear algebra. A fixed linear decoder applied to a rotated input is a different functional.
The script prints this warning above the table itself so nobody mistakes it for a result.

It's here because it's the cleanest form of a real confound: a big self-vs-other gap in explainer
performance is exactly what pure basis misalignment predicts, with no privileged information
anywhere. The gap alone doesn't prove privileged access.

The rotation-angle sweep matches the closed form `2cos(θ) − 1` to within 0.004, which is a check on
the implementation. The partial-alignment sweep is the one part I'd call mildly informative:

```
  k/d       R^2
  0.00      -0.9975
  0.50      -0.9542
  0.75      -0.5977
  0.92      +0.3610
  1.00      +1.0000
```

Alignment buys almost nothing until it's nearly complete. At half the dimensions aligned you're no
better off than at zero. That's relevant to Li et al. (arXiv:2511.08579), who find pre-training an
alignment projection lifts a 70B explainer a lot — if alignment were gradual, partial alignment
would be a weak story for a big jump. Because it's closer to all-or-nothing, representational
alignment on its own is a sufficient explanation for a large gap.

### `layer_selection_bias.py` — textbook multiple comparisons, applied here

Every layer's true AUC is 0.5 by construction. Only noise varies.

```
  L (layers)  mean max AUC   p95 max   bias
  8           0.5580         0.6001    0.0580
  16          0.5718         0.6091    0.0718
  32          0.5846         0.6201    0.0846
  48          0.5909         0.6256    0.0909
```

At 32 layers, picking the best one and reporting it gives you a mean AUC of 0.585 against a true 0.5,
with the 95th percentile at 0.620. An "above chance" probe result in that range is consistent with
no signal at all.

This is standard order statistics. I computed it because it applies directly to the eighteen-method
evaluation I'm criticising, and the fix is cheap — pick the layer on a split you don't report on.

### `surface_vs_internal_toy.py` — a simulation, and its output depends on my parameters

AUC drop when the surface direction is removed, swept over the surface–internal correlation ρ:

```
  rho    AUC clean   drop(zero)   drop(random)
  0.00   0.795       0.000        0.000
  0.50   0.817       0.019        0.025
  0.90   0.858       0.063        0.104
  0.95   0.849       0.069        0.104
```

The drop scales with ρ and tops out around 0.10. I originally wanted to say this makes the GPU
experiment "confirmatory" — that's too strong. The numbers depend on noise level, dimensionality and
weights that I chose, so I could have tuned it to predict a different drop. Treat it as a rough
expectation, not a prediction.

### `scrub_validation_protocol.py` — a spec with tests, not a simulation

The part that matters is the adversarial control: a scrub that strips the property gets rejected.

```
  Adversarial text: 'The weather today is pleasant and the sky is clear.'
  All adversarial scrubs correctly rejected: True
```

The checklist pass rates in the first table look bad for `register_shift` and `structure_shuffle`
(0.00–0.33 on `surface_cue_removed`). That's a property of the check, not the scrubs — that column
looks for removal of literal keywords, and those two strategies deliberately change formality and
clause order instead. I left it failing rather than tuning the check, because a checklist that
scores everything 1.00 isn't doing any work.

`pytest tests/` — 12 passed.

## Scope

- All four experiments are synthetic. They size the failure modes; they don't show any real probe
  reads surface text.
- The real test needs a GPU and has not been run. Nothing above depends on it.
- The scrub validation uses rule-based scrubs and keyword property checks, standing in for the LLM
  judge the real thing needs. It validates the protocol logic, not paraphrase quality.

## Structure

```
src/           scrub strategies, layer-wise activation extraction, probes, plotting
experiments/   four CPU experiments — these run
notebooks/     surface_scrub_t4.ipynb — Kaggle T4, NOT RUN
run_sweep.py   CLI for the layer sweep
results/       figures
```

## Running it

```bash
pip install -r requirements.txt
python experiments/basis_rotation.py
pytest tests/
```

All scripts take `--seed` and `--dry-run`. Everything CPU-side finishes in under two minutes total.

## Compute

CPU for everything above. The notebook targets a free Kaggle T4 with Qwen2.5-1.5B-Instruct in fp16 —
about 3GB of weights, one layer of activations at batch 8 / seq 256 / hidden 1536 is a few hundred
MB, so 16GB is comfortable. A 7B model in fp16 wouldn't fit alongside; that needs 4-bit. Activations
are pulled one layer at a time and moved to CPU immediately, with `empty_cache()` and `gc.collect()`
between layers.

## Status

CPU experiments: run, real numbers above, 12 tests passing.
GPU notebook: written, never executed, all cells empty.

## Reading

- https://arxiv.org/abs/2511.08579 — Li et al., *Training LMs to Explain Their Own Computations*.
  Worth reading Table 1 carefully: closely related models score comparably to true self-explanation,
  and the caption bolds differences that aren't significant. The alignment-projection result is the
  bit that matters for `basis_rotation.py`.
- https://transformer-circuits.pub/2022/toy_model/index.html — Elhage et al., superposition
- https://arxiv.org/abs/2311.03658 — Park et al., linear representation hypothesis
- https://arxiv.org/abs/2308.09124 — Hernandez et al. Linear decoding works for a *subset* of
  relations, not most — the probe approach here inherits that limit.
- https://arxiv.org/abs/2405.12250 — Razzhigaev et al., *Your Transformer is Secretly Linear*.
  Note that linearity *decreases* when the residual component is removed; the residual stream does
  most of the work, which is why that's what I probe.
- https://arxiv.org/abs/2412.14093 — Alignment Faking
- https://apartresearch.com/project/a-disposition-not-a-principal-secret-loyalty-as-a-stabilised-persona-21wo
  — the prior work this extends and criticises
