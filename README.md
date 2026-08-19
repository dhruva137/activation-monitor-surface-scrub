# Activation Monitor — Surface Scrub

**The gap this addresses.** In our Apart Research paper on secret loyalty, we applied eighteen
detection methods to a model organism with a hidden objective. We evaluated each probe on
activations from a single layer chosen by convention, and reported accuracy on the evaluation set
we built. What we never did was test whether the detection signal tracked *internal state* or
*surface text*.

There was no held-out condition where the target behaviour was present but the textual surface cues
were stripped. So we cannot rule out that the probes achieving above-chance detection were reading
verbalization artifacts.

**What I want to test.** Does probe AUC survive when surface cues are paraphrased away while the
underlying property is preserved?

## Design

1. Train a probe on residual-stream activations for a target property
2. Build a held-out set where the property holds but surface cues are scrubbed —
   paraphrase, synonym substitution, register shift
3. Compare AUC clean vs scrubbed
4. Sweep layers rather than fixing one by convention

## What would change my mind

If AUC holds on scrubbed text, that is genuine evidence the probe reads internal state. If it
collapses, the original result was surface-text detection wearing an activation-probe costume.

## Compute

Designed for a single T4 (Kaggle free tier). 1–7B open-weight model, activations batched layer
by layer.

## Status

Scrubbing pipeline and layer-sweep harness in progress.

## Related

- https://apartresearch.com/project/a-disposition-not-a-principal-secret-loyalty-as-a-stabilised-persona-21wo
