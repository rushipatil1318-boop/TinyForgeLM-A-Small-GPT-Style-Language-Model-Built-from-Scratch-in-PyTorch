# GitHub and CV scope

The current code implements a small debug language-model baseline. Publish the
repository as **In Progress**, with the actual run reports and the planned
A/B/C/size-ablation protocol clearly separated.

Suggested concise CV wording after you run and can explain the baseline:

**TinyForgeLM — Small Language Model Research (In Progress)**

Developing a decoder-only Transformer in PyTorch with a custom byte-level BPE,
manual causal attention, next-token training and checkpoint resuming; controlled
data-quality experiments are planned.

Use your own recorded results when describing a run you performed. The Linux
reference measurements supplied with this milestone are explicitly labelled as
reference evidence. There is no trained 20–50M model, completed quality study or
cloud deployment to claim at this stage. Record the functions you implemented,
reviewed or changed and your understanding in the learning log.

Upload the full project source with `README.md` at the repository root. Generated
`runs/` are ignored; do not rely on uploading the training-update ZIP alone as a
complete repository. Preserve the original project files when applying the
update. GitHub Actions is configured but has not been executed on GitHub yet.
