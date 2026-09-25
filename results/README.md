# Results

Durable, git-tracked records of evaluation runs — the source for comparison
tables in the writeup.

Written by `associative_learning.tracking.save_result(name, payload)`. Each
file is plain JSON capturing the metrics **plus** the config that produced them
(encoder ids, pooling, split seed, git sha), so a number can always be traced
back to the code and data that generated it.

## Why this exists alongside wandb

wandb is for watching runs live. This directory is for *reproducing the
comparison afterwards* — it needs no account, no network, and no dashboard, and
it cannot expire. If a result exists only in wandb, nobody can verify it later.

Keep files flat and one-per-experiment, e.g. `core_eqprop.json`,
`baseline_linear.json`, `baseline_infoNCE.json`.

Regenerate a table across all records with `scripts/` (to be added).
