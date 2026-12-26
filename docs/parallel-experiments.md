# Bounded parallel tuning and training

Both stage-5 commands accept a worker limit. The coordinator skips completed
matching jobs before putting anything on the worker queue, then runs only missing
trials or variant/seed runs in isolated Python processes.

## Set the worker count

Use a CLI override for one run:

```bash
python -m afhe tune --profile colab --parallel 3
python -m afhe train --profile colab --parallel 3
```

Or set a default in `configs/config.yaml`:

```yaml
compute:
  parallel: 1
```

The default is deliberately conservative. Raise it gradually after observing GPU
memory and throughput. `--parallel N` overrides `compute.parallel`.

## Scheduling behavior

- Tuning: completed matching hyperparameter trials are reused. All remaining
  trials across the requested tuning models share one bounded worker queue.
  Best hyperparameters are selected and saved only after the requested trials
  for that model have results.
- Training: completed matching variant/seed runs are reused. All remaining
  variant/seed jobs share one bounded worker queue.
- Worker processes use independent model instances and deterministic job keys.
  Failed workers are retried up to `compute.retries` times and resume from their
  existing epoch checkpoints.
- The coordinator alone schedules work and reads results. Workers write only
  their own run/checkpoint keys to the shared local SQLite database. SQLite WAL,
  transactions, and the busy timeout serialize database writes safely.
- When `compute.threads` is zero, worker processes receive a CPU thread limit
  derived from available CPU cores divided by the worker count. An explicit
  `compute.threads` value is respected.

## Choosing a useful number

Parallel jobs are a limit, not a promise that more workers are faster. Each
worker has its own model and CUDA context, so too many GPU workers can exhaust
VRAM or reduce throughput through contention. On CPU, too many workers can
oversubscribe cores and memory bandwidth.

Start with `--parallel 2`, measure completed jobs per hour and peak memory,
then try 3 or 4 only if throughput improves and memory remains safe. For a
single GPU, the best setting may be 1 or 2. CPU-only runs may benefit from a
larger value, depending on core count and model size.

Parallelism applies to `tune` and `train`; run evaluation, analysis, stats,
and reporting after the worker command has completed. Do not start a second
independent pipeline command or run the Colab restore helper while this
coordinator is active.
