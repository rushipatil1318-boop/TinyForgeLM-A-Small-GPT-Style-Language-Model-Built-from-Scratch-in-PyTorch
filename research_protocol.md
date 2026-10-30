# Proposed TinyForgeLM protocol — not executed

## Question and scope

How do raw, deduplicated, and filtered-plus-deduplicated training sets affect
this small language model when the number of next-token training targets is
held fixed? These interventions change duplication, sampling and text content;
an effect is not automatically proof of a universal concept of data quality.

## Data provenance and leakage controls

1. Record the TinyStories dataset revision, split names, loader version, source
   IDs and content hashes before preprocessing. Do not commit the full corpus.
2. Work with a documented, bounded subset first. Preserve whole stories. Never
   form train/validation windows before assigning documents to splits.
3. Identify exact/normalized duplicate groups and near-duplicate clusters across
   the full selected training and evaluation pools. Record normalization and
   near-duplicate algorithm/threshold, and audit representative pairs. Exact
   hashes alone do not establish the absence of near-duplicate leakage.
4. Preserve the official training/evaluation boundary. Split the chosen official
   validation pool into development validation and final test by duplicate
   cluster. Keep one representative per evaluation duplicate cluster. Remove
   every training story whose cluster intersects either evaluation split. Never
   move evaluation text into training. Report how many documents were removed.
5. Fit BPE exactly once on a fixed, capped **training-only** sample after leakage
   removal. Record the sample IDs, byte cap, configuration and tokenizer hash.
   Use the same frozen tokenizer in every comparison, including size ablations.
   All arms share this tokenizer-training exposure; record that explicitly.
6. Choose filter rules on training text, and freeze them before comparison runs.
   Do not choose thresholds or prompts after inspecting final-test outcomes.
   In the first implementation, assert empty normalized-hash intersections and
   clearly state whether the near-duplicate audit is implemented or still open.

## Main data variants

| Arm | Training documents, after common cross-split leakage removal |
|---|---|
| A | Original text with within-training duplicates retained |
| B | One deterministic representative per chosen training duplicate cluster |
| C | Apply the preregistered filters, then retain one eligible representative per cluster |

Apply filters before choosing C's representative, so a rejected duplicate does
not discard an eligible member by accident. Record exact vs near dedup policy,
filter pass/reject counts and source-ID manifests for every arm. Preserve original
text for the model; normalization used for matching need not rewrite its input.
Possible filters include predefined length limits and malformed-text checks;
they are measurable heuristics, not gold quality labels.

## Controls and token accounting

- Fix architecture, initialization seed list, tokenizer/hash, sequence length,
  effective batch size, optimizer, clipping, precision and schedule in configs.
- Count actual non-padding **loss target** tokens consumed by the optimizer.
  Tokenizer fitting, validation and generation are not part of that budget.
  Make the budget divisible by an update's target count, or implement explicit
  final-update masking. Log consumed tokens; matching update counts alone is
  insufficient. Parameterize any learning-rate schedule by consumed tokens.
- Use deterministic per-seed data orders. Log unique documents/tokens, repeats,
  passes through the corpus, EOS handling and story packing/context resets.
  Smaller arms may repeat more often at the same token budget; report this.
- Compare the final budget-matched checkpoints primarily. Record validation
  checkpoints consistently; do not give one arm more training or tuning.
- Checkpoints must include model/optimizer/scheduler states, config, tokenizer
  hash, step/token counters, data order/cursor, and Python/NumPy/PyTorch/CUDA RNG
  states as applicable. Test reload logits and continuation, not just file IO.
- Use the same preregistered seeds across arms. A one-seed debug run verifies
  plumbing only. Plan three or more paired seeds if compute permits; otherwise
  report the actual number and its limitations. Do not invent variance.

## Separate data-size ablation

The main A/B/C comparison does not show that quality beats additional raw data.
Add nested, training-cluster-safe small and larger raw-data pools, with recorded
source manifests. Compare raw-small/raw-large and filtered-small/filtered-large
at a common token budget where feasible. Report both unique corpus size and
total training exposure. Distinguish fixed-compute results from any separately
labelled increased-budget experiment. Keep overlap rules, model, tokenizer,
evaluation and seed list fixed. Interpret the results only for tested sizes,
budgets, filters and model capacities.

## Measurements to implement

| Measurement | Definition / evidence |
|---|---|
| Held-out loss | Total NLL divided by evaluated target count, not an unweighted mean of variable-sized batches |
| Perplexity | `exp(mean NLL)` with natural logs; handle overflow explicitly |
| Repetition | Preregister a repeated n-gram statistic on fixed prompts and decoding settings |
| Coherence | Blind rubric ratings with fixed prompts; distinguish human/LLM judges and report agreement where available |
| Throughput | Optimizer-target tokens/s, with warmup and GPU synchronization rules stated |
| Time | Separate setup/tokenization/training/validation and end-to-end wall time |
| Memory | Peak device allocated/reserved memory plus measured host RSS where supported |
| Seeds | Per-seed values, paired differences and mean/dispersion when enough runs exist |

Keep generation temperature, top-k, prompt set, output length and sampling seeds
fixed for qualitative comparisons. A few attractive examples are not a metric.
Use validation for development and final test once the protocol is frozen.

## Scale gate

Start with a debug proposal such as 2 layers, width 128, 4 heads, context 128 and
small batches. This is a proposed shape, not a benchmarked configuration. Count
parameters from the actual implementation. Run forward/backward, causal-mask,
checkpoint-resume and held-out-loss checks, then profile tokens/s and memory.
Only consider 20–50M parameters when measured resources and a concrete experiment
budget justify it. KV caching and LoRA remain later extensions.
