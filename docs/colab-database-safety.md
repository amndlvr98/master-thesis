# Colab database safety and recovery

The pipeline uses SQLite WAL mode with `synchronous=FULL`, a 60-second busy timeout, and verified periodic online backups. Keep the active database on Colab's local VM and snapshots on Google Drive. This avoids running SQLite directly on a Drive mount.

## 1. Mount Google Drive

Run once per Colab runtime:

```python
from google.colab import drive
drive.mount("/content/drive")
```

Do not run `prepare`, `data`, or `embed` when resuming an already prepared dataset.

## 2. Automatically restore and resume

From the repository root, run:

```bash
!python scripts/colab_resume.py
```

The helper:
1. Finds the newest `afhe_*.db` snapshot in `/content/drive/MyDrive/master-thesis-outputs/automatic_backups`.
2. Checks snapshots newest-first with SQLite `PRAGMA integrity_check` and skips unhealthy files.
3. Restores the selected snapshot to `/content/afhe_work/colab/afhe.db` using SQLite's online backup API.
4. Starts `python -m afhe tune` with verified Drive snapshots every 300 seconds.

The script defaults to the `colab` profile and `tune`. To run another supported pipeline command:

```bash
!python scripts/colab_resume.py --command train
!python scripts/colab_resume.py --command eval
!python scripts/colab_resume.py --command analyze
!python scripts/colab_resume.py --command stats
```

You can override `--backup-dir`, `--db-dir`, `--profile`, and `--backup-interval` if your paths or desired interval differ. The helper intentionally restores the latest valid snapshot over the local working copy; do not run it while another pipeline process is writing to that database.

## 3. Backup and recovery behavior

The CLI creates an immediate verified snapshot, then snapshots at the configured interval, and writes a final snapshot on normal exit. Snapshots are created with SQLite's online backup API, checked with `PRAGMA integrity_check`, atomically published, and retained according to the database backup retention setting.

A hard Colab termination can prevent the final snapshot. At most the work since the last completed periodic snapshot may need to be repeated. Training checkpoints saved in the selected snapshot are restored with the database.

## Notes

- The Drive mount must be available before running `scripts/colab_resume.py`.
- The automatic backup directory must already contain at least one valid `afhe_*.db` snapshot. If it is empty, seed it once from a known-good prepared database before using the helper.
- Keep a separate known-good backup unchanged.
- Do not let two independent pipeline commands write to the same database simultaneously.
- Snapshots are recovery points, not a way to keep a Colab runtime alive. Colab may still terminate sessions due to platform limits.
- A local VM database is lost when the VM is deleted; recovery depends on the verified Drive snapshots.
