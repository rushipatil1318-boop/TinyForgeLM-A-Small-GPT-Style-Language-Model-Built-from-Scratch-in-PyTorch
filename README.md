# TinyForgeLM

**Status: working debug baseline; controlled data-quality experiments are planned.**

A small decoder-only language model built with ordinary PyTorch layers and
explicit causal attention. The learning path starts with our byte-level BPE,
embeddings and attention, then reaches real TinyStories training, held-out
validation, checkpoint save/reload/resume and temperature/top-k generation.

## Run the training milestone

Use the project root: the folder containing `tinyforgelm`, `scripts`, `configs`
and this README. The guided Windows setup has Python 3.11.9 and
PyTorch 2.2.2+cpu. The reference training run used Linux, Python 3.12.14 and
PyTorch 2.2.2+cpu. For a new CPU environment, install the tested dependencies:

```bash
python -m pip install -r requirements-debug.txt
```

Then run:

```bash
python -m scripts.run_debug_baseline
```

The command reads `configs/train_debug.json`, prepares bounded data, fits and
freezes a training-only BPE, runs half the budget, exits that Python worker,
then starts a fresh worker to resume the remaining budget. It checks checkpoint
reload logits and sampler state and prints final validation and a generation
sample. An existing checkpoint is resumed; a completed budget is not trained
again. Use a new `output_dir` in a copied config for an independent experiment.

The first invocation needs Internet access for the pinned public dataset.
Subsequent invocations verify and reuse cached data. Nothing in this command
publishes a repository, starts a server or provisions cloud resources.

## Debug configuration

| Setting | Value |
|---|---:|
| Official training stories requested | 128 |
| Official validation stories requested | 16 |
| Training-only BPE fitting cap | 32,768 bytes |
| BPE target vocabulary | 512 |
| Context / embedding width | 32 / 32 |
| Transformer blocks / attention heads | 2 / 4 |
| Batch size / dropout | 2 / 0.0 |
| Applied training target-token budget | 8,192 |
| AdamW updates / constant learning rate | 128 / 0.001 |
| Seed / CPU threads | 42 / 2 |

One update uses 2 × 32 = 64 next-token targets. EOS targets count; padding is not
used. Checkpoint counters track the actual target count. Validation and
checkpoint checks are outside the optimization budget. The tokenizer is fitted
once and reused after resume. The earlier four-story tokenizer demo has a
separate 288-token vocabulary; it is not used for TinyStories training.

## Data provenance and split controls

Source: [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`, files
`TinyStories-train.txt` and `TinyStories-valid.txt`.
The dataset card lists CDLA-Sharing-1.0. Data are downloaded for local use and
are not included in this update archive.

The debug subset is the first N complete stories, not a representative random
sample of all TinyStories. NFKC/casefold/whitespace matching and word-5-gram
Jaccard clustering (threshold 0.8) identify duplicate groups across the selected
pools. Training clusters touching validation are removed, and validation gets
one representative per cluster. Within-training duplicates are retained in
this raw-data baseline. This heuristic cannot guarantee detection of every
semantic paraphrase. The manifest records selected source IDs and hashes.

Stories are concatenated with EOS. Training contexts may cross story boundaries.
Validation uses deterministic windows and counts each target once, weighting
loss by its target count. Validation is a development split; a final test set
and the A/B/C experiment are still future work.

## Actual reference evidence

The Linux CPU debug run trained 59,072 parameters on 8,192 targets:

| Measurement | Observed value |
|---|---:|
| Initial development-validation loss | 6.2443 |
| Final development-validation loss | 5.3527 |
| Final perplexity | 211.1771 |
| Evaluated validation targets | 4,505 |
| Checkpoint reload | Passed |
| Fresh-process resume vs uninterrupted weights/RNG | Exactly equal |

Twenty-five automated tests passed locally. These include a dropout/AdamW
continuation test, validation weighting, overflow handling, duplicate-cluster
controls and top-k=1 sampling. See [the report](reports/experiment_report.md)
and [machine-readable reference evidence](reports/debug_baseline_reference.json).
These are reference measurements, not claims about a run on the reader's machine.

Generation is still poor; the actual unedited sample is in the report. This
small run verifies the pipeline. It establishes no data-quality conclusion,
coherence score, seed variation or large-model performance claim.

## Tests and earlier lessons

```bash
python -m unittest discover -v
```

This runs 25 unit tests without downloading TinyStories. Earlier guided commands
remain available: `python -m scripts.tokenizer_demo`,
`python -m exercises.check_lesson01`, `python -m tinyforgelm.attention` when the
single-head lesson file is present, and
`python -m tinyforgelm.transformer_blocks`.
Run the toy tokenizer demo before `python -m tinyforgelm.model`, whose teaching
checks load that saved toy tokenizer.

## Files and outputs

- `tinyforgelm/tokenizer.py`: own BPE training/encode/decode/save/load.
- `tinyforgelm/transformer_blocks.py`: explicit multi-head attention and residual blocks.
- `tinyforgelm/model.py`: embeddings, stacked blocks and next-token logits/loss.
- `scripts/prepare_debug_data.py`: bounded downloads, leakage checks, BPE fitting and hashes.
- `scripts/train_debug.py`: AdamW, validation, logging, checkpoints, resume and generation.
- `scripts/run_debug_baseline.py`: starts and resumes two separate Python workers.
- `configs/train_debug.json`: all data and training choices.
- `docs/lesson_training_mr.md`: Marathi run guide and concept explanations.

Generated files stay under `runs/tinystories_debug/`, already ignored by Git:
`data/manifest.json`, frozen `data/tokenizer.json`, token streams,
`checkpoint.pt`, `training_log.jsonl`, and per-stage `summary_*.json`.
Checkpoint payloads include optimizer state, model/run configuration, data and
tokenizer fingerprints, counters, Torch RNG state and the sampler-generator state.
No scheduler is used: the learning rate is constant in this baseline.

`training_target_tokens_per_second` measures optimizer-target throughput over
training-step time, excluding preparation, validation and checkpoint checks.
Memory is the current worker's peak RSS where Python's `resource` supports it;
it is unavailable through this helper on Windows and is reported as null there.
Do not relabel it as whole-system memory or GPU memory.

## Next research milestones

Compare raw / deduplicated / filtered-plus-deduplicated data with the same frozen
tokenizer, architecture, budget, optimizer settings and evaluation. Add a separate
data-size ablation, multiple seeds, fixed-prompt repetition/coherence evaluation
and fuller resource measurements. See `docs/research_protocol.md` from lesson 1.
Consider scale and cloud training after profiling. A public inference demo comes
after an evaluated checkpoint and deployment checks.

Keep `In Progress` visible on GitHub and the CV. Record your own run outputs,
implementation work, explanations and review feedback in your learning log.
