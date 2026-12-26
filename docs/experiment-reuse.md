# Reusing completed tuning and training jobs

The `tune` and `train` commands are job schedulers. Changing which variants or
seeds are requested must not change the identity of an individual experiment.

## What is reused

A tuning trial is identified by its resolved variant configuration, hyperparameter
values, seed, data/protocol/embedding identity, and trial kind. A final run uses the
same identity with its final seed and selected hyperparameters.

The scheduler-only lists `train.variants` and `train.seeds` are deliberately
excluded from the run fingerprint. The individual seed is still part of the key.
Consequently, adding/removing/reordering requested variants or seeds does not
invalidate jobs that have already completed.

When the new fingerprint is first used, the code also checks older completed
database rows by reconstructing their identity from the saved configuration
snapshot. This makes completed jobs from databases created before this change
reusable; their stored key is normalized in place. A final run with trainable
parameters is reusable only when its saved model weights are present.

## What is not silently reused

Changes to effective data, protocol, embedding, model, or training settings still
produce a different identity and require a new run. This is intentional: a changed
learning rate, architecture, loss, seed, dataset, or other result-affecting setting
must not accidentally reuse weights from a different experiment.

For tuning, already completed trials with the same hyperparameter values are reused.
If the search space or trial budget is expanded, only newly requested hyperparameter
combinations are executed. The best hyperparameters are then selected from the
requested trial set and saved as usual.

## Typical workflow

Edit `train.variants` to include the new variants, then run:

```bash
python -m afhe tune --profile colab
python -m afhe train --profile colab
```

The commands still walk the requested variant/seed plan, but completed matching
jobs are read from SQLite rather than trained again. Newly added variants and
missing seeds are the only training jobs submitted. Evaluation, analysis, stats,
and report stages can then consume all completed final runs in the same profile
database.

Do not run independent pipeline writers against the same SQLite database in
parallel. Use the existing isolated worker mechanism under one coordinator; the
database safety guide explains the restriction.
