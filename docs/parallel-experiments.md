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
- Training: completed matching variant/seed runs are reused. The remaining
  variant/seed jobs are distributed round-robin into fixed worker lanes. The
  lane sizes differ by at most one: 21 pending jobs with 3 workers means
  exactly 7 jobs per worker. Each worker completes its assigned jobs
  sequentially; no job is duplicated or dynamically moved to another lane.
- Tuning uses the same balanced-lane assignment for its unfinished trials.
- Worker processes use independent model instances and deterministic job keys.
  Failed workers are retried up to `compute.retries` times and resume from their
  existing epoch checkpoints.
- The coordinator alone schedules work and reads results. Workers write only
  their own run/checkpoint keys to the shared local SQLite database. SQLite WAL,
  transactions, and the busy timeout serialize database writes safely.
- Each worker gets CPU thread limits for OpenMP, MKL, OpenBLAS, NumExpr, and
  PyTorch based on available CPU cores divided by the worker count. This avoids
  native math libraries multiplying the thread count across workers.
  `MALLOC_ARENA_MAX=2` and disabled tokenizer parallelism reduce avoidable
  per-process memory overhead. An explicit `compute.threads` value is respected.
- On CUDA, if `compute.gpu_mem_fraction` is unset, each parallel worker is
  automatically limited to `0.9 / parallel` of the GPU allocator budget
  (30% each with three workers), leaving 10% headroom. An explicit
  `compute.gpu_mem_fraction` setting or CLI override takes precedence.
- Progress display: the coordinator is the only process that writes
  to the terminal. Worker stdout/stderr is captured and relayed through the
  coordinator's logger-safe terminal writer; child processes never write over
  the bars. All logs are printed above one fixed block at the bottom containing
  the overall stage bar and two persistent rows per worker (epoch completion
  and current-epoch batches). Those rows keep their positions while their
  descriptions update for the active variant, seed/trial, and stage.

## Choosing a useful number

Parallel jobs are a limit, not a promise that more workers are faster. Each
worker has its own model and CUDA context, so too many GPU workers can exhaust
VRAM or reduce throughput through contention. On CPU, too many workers can
oversubscribe cores and memory bandwidth.

For a CUDA run with three workers, the automatic per-worker allocator cap is
30%. This is PyTorch allocator accounting, not a reservation of physical VRAM.
For CPU runs, native thread pools and allocator arenas are limited, but the
operating system does not provide a portable per-worker RAM quota through this
CLI. Three simultaneous model processes still need enough total RAM. If the
editor or OS is still under memory pressure, reduce to `--parallel 2` or
`--parallel 1`, and reduce `train.batch_size` (and, where appropriate,
`train.n_neg`). A balanced split gives each worker the same number of jobs;
it does not make each individual model use less RAM.

Parallelism applies to `tune` and `train`; run evaluation, analysis, stats,
and reporting after the worker command has completed. Do not start a second
independent pipeline command or run the Colab restore helper while this
coordinator is active.
