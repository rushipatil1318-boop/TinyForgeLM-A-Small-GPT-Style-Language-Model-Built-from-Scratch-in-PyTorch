# TinyForgeLM — first training milestone

Date: 2026-10-30. Status: a working, very small debug baseline.

## Scope and provenance

The user supplied successful Windows logs for the tokenizer, learner exercise,
single-head attention, embeddings, multi-head/block gradients and the full-model
forward/loss/causality checks. Those Windows logs used Python 3.11.9 and
PyTorch 2.2.2+cpu. The earlier toy model had 44,736 parameters and pretraining toy
loss 5.67. It used a separate 288-token teaching tokenizer.

The training measurements below were actually obtained in the assistant's
Linux reference environment, Python 3.12.14, PyTorch 2.2.2+cpu, NumPy 1.26.4,
with two Torch CPU threads. They are not measurements from the user's Windows
training run, which has not yet been supplied.

Data came from the official TinyStories repository at revision
`f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`. The bounded sample retained 128 training
and 16 development-validation stories after the configured split checks.
BPE fitted only on 32,768 training bytes. Its actual vocabulary was 512.
The resulting streams contained 43,814 training tokens and 4,506 validation
 tokens; 4,505 validation targets were evaluated.

## Observed primary debug run

| Item | Actual value |
|---|---:|
| Trainable parameters | 59,072 |
| Applied optimizer-target tokens | 8,192 |
| AdamW updates | 128 |
| Seed | 42 |
| Initial validation loss | 6.2443263797 |
| Final validation loss | 5.3526972943 |
| Final perplexity | 211.1771372514 |
| Measured training-step time | 0.540883 seconds |
| Target throughput over training-step time | 15,145.61 targets/second |
| Initial command wall time including setup/data/validation/reload | 26.49 seconds |
| Peak RSS of the final training worker invocation | 293.324 MiB |

Throughput excludes preparation, validation and checkpoint checks. Peak RSS is
per worker, not whole-system or GPU memory. Rerunning a completed checkpoint can
report a different current-worker peak while reusing saved training counters
and training-step time; keep the invocation provenance when comparing resources.

At update 64 the first process saved its state. A new Python process resumed
at 4,096 targets and completed the remaining 4,096 targets. Reloaded logits and
sampler state matched. A separate uninterrupted verification run also processed
8,192 targets; all final model tensors and both RNG states were exactly equal
to the resumed run. This extra verification run is separate compute, not part
of the primary run's reported 8,192-target optimization budget.

Twenty-five unit tests passed. They include next-update equivalence with
nonzero dropout and AdamW state, data-fingerprint refusal, target-weighted
validation, perplexity overflow, transitive duplicate-cluster leakage controls,
and top-k=1 seed independence.

## Unedited generated sample

Prompt: `Once upon a time`; temperature 0.8; top-k 20; sampling seed 142.

> Once upon a timeuc uneguatdy uetol susd rusred grgge y fgf t

Generation is poor. The debug run demonstrates that the training/validation/
checkpoint pipeline works; it is not evidence of coherent story generation.

## Limits and next experiments

Only one seed and a small prefix subset were used. This is development
validation; a final test set is still to be established. The word-5-gram leakage
rule is a heuristic. Data quality arms A/B/C, the independent data-size ablation,
seed variation and fixed-prompt repetition/coherence evaluation have not run.
No conclusion about data quality versus quantity or production readiness is
supported. Windows training resource metrics remain to be collected; the
standard-library RSS helper reports null there.

The source, config, selected IDs/hashes and measured JSON evidence accompany
this milestone. Keep the research project marked **In Progress**.
