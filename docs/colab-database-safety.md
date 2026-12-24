# Colab: database safety and resuming after a lost session

Design: the **working database lives on the VM's local disk** (`paths.db_dir`, e.g. `/content/afhe_work`), the **snapshots live on Google Drive**. SQLite runs in WAL mode with
`synchronous=FULL` (a committed transaction survives the loss of the VM), a 60 s busy timeout, and verified online backups (`afhe/backup.py`): SQLite's backup API (consistent while workers write),
`PRAGMA integrity_check`, atomic publication, newest `backup.keep` snapshots kept. Never run SQLite directly on a Drive mount.

## What is resumable, and how much a crash can cost
| Part | Checkpoint | Work lost at most |
| :-- | :-- | :-- |
| Tuning trials, final runs | each finished run is a row in `runs` | the trial in progress |
| Expert training (base and every item fold), refit | after every epoch, table `ckpt` (`key/base`, `key/f0` ...) | the epoch in progress |
| Gate training (stage 2) | every `fuse.checkpoint_every` batches and after every epoch, per step: `key/gate/cv0 ... cvK`, `key/gate/final` | `fuse.checkpoint_every` batches |
| The database itself | snapshots every `backup.interval` seconds | `backup.interval` seconds of everything above |
A restart continues at the exact epoch and batch; finished steps (expert nets, cross-validation folds, the gate) are skipped. Epoch shuffles are seeded by (seed, epoch), so a resumed epoch sees the same batches.

## Steps
1. Mount Drive once per runtime: `from google.colab import drive; drive.mount("/content/drive")`. Check the runtime type: **GPU** (a CPU runtime makes a gate epoch 20-50x slower).
2. After a lost session, from the repository root: `!python scripts/colab_resume.py` (or `--command train|eval|analyze|stats|diagnose`). It restores the newest healthy snapshot and restarts the command with snapshots every 300 s.
   The restore alone: `python -m afhe restore --profile colab --backup-dir <dir> --set paths.db_dir=/content/afhe_work`. A local database that is already at least as far along as the snapshot is kept (use `--force` to replace it).
3. Do not run `prepare`, `data` or `embed` again on a prepared data set. Two commands must never write to the same database at the same time.

## Notes
- Seed the backup directory with one valid snapshot (or start any long command once with `--backup-dir`: it writes an immediate snapshot).
- A hard termination skips the final snapshot; the periodic ones remain. Colab limits are a platform matter; snapshots are recovery points, not a keep-alive.
- Keep one separate known-good snapshot that nothing overwrites.
