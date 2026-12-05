# Hardware & data-size profiles (configs/config.yaml, Part B)
Pick ONE profile and use it for every step (`--profile NAME` on each command, or `export AFHE_PROFILE=NAME` in Git Bash).
Each profile has its own data/results/checkpoint folders, so profiles never overwrite each other.
Precedence: config.yaml Part A < profile < variant < `--set key=value`. Combine with `+` (e.g. `colab+full`).

| profile | target | data (users) | batch | key options |
|---|---|---|---|---|
| quick | any, pipeline check | 2k | default | 3 epochs |
| cpu | i7-5820K, no GPU | 3k, seq 30 | 128, n_neg 50 | device cpu, 15 epochs |
| gtx950 | GTX 950 ~1.5GB | 10k, seq 30 | 32 x accum 4 | grad_ckpt, no AMP, mem cap 0.75 |
| colab | Colab free T4 | 20k, seq 50 | 256 | fp16 AMP, outputs on Drive |
| full | modifier | all users | - | 30 epochs |

Options: `hw.device auto|cpu|cuda`, `hw.threads`, `hw.gpu_mem_fraction`, `hw.amp`, `hw.accum_steps` (effective batch = batch x accum),
`hw.grad_ckpt` (Mamba activation checkpointing), `hw.eval_batch_size`; `data.user_sample_pct`, `data.max_users`, `data.max_seq_len`, `data.max_lines`, `train.n_neg`, `train.epochs`, `train.patience`.
If the GPU runs out of memory: lower `train.batch_size` (raise `hw.accum_steps` to keep the effective batch), lower `data.max_seq_len`, enable `hw.grad_ckpt`. Epoch logs print peak GPU memory.

## Local (cpu / gtx950)
```
export AFHE_PROFILE=gtx950        # or cpu
python -m src.data.preprocess     # raw -> data/proc_gtx950  (--debug for a tiny check)
python -m src.data.split
python -m src.data.embed
python -m src.train.run --variant mamba --seed 1
python -m src.train.sweep --seeds 1
python -m src.eval.report
```
## Colab
1. Locally: `export AFHE_PROFILE=colab`, run preprocess/split/embed (outputs go to `./drive_afhe/proc`).
2. Copy the folder `drive_afhe` to Google Drive as `MyDrive/afhe`.
3. In Colab: mount Drive, clone the repo (branch feature/afhe-rec-implementation), `pip install -r requirements.txt`, then
   `python -m src.train.sweep --profile colab --seeds 1` (results + checkpoints land on Drive; rerun the same command after a disconnect).
4. Gate analysis / report: `python -m src.eval.gate_analysis --profile colab --seed 1`, `python -m src.eval.report --profile colab`.
Tip: raw-file user sampling is hash-based (low RAM). If too few users survive 5-core, raise `data.user_sample_pct`.

## Progress & logs
Every script shows tqdm progress bars (raw-file read with ETA, split, eval candidates, training batches with live loss, validation/test) and
timed `[start]/[done]/[FAILED]` steps. Everything is also appended to `<paths.results>/logs/<name>.log`
(e.g. `results/gtx950/logs/preprocess.log`, `split.log`, `embed.log`, `mamba_s1.log`, `sweep.log`), each line with wall time and elapsed `[h:mm:ss]`.
Resumed runs keep appending to the same log.

## GPU not detected?
`python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_arch_list())"`.
If `cuda.is_available()` is False you have a CPU-only PyTorch build; install a CUDA build (https://pytorch.org/get-started/locally/). The GTX 950 is Maxwell (sm_52):
if `sm_52` is not in the arch list of the build, that GPU cannot be used by it -> use the `cpu` profile locally and Colab for heavy runs.
