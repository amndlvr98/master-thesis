# Colab database safety and recovery

The pipeline now uses SQLite WAL mode with `synchronous=FULL`, a 60-second busy timeout, and optional periodic online backups. Use a local VM database while training; write verified snapshots to Google Drive. This reduces exposure to Drive-mounted SQLite locking/synchronization and gives you a recovery point after a Colab disconnect.

## 1. Prepare a local working copy

Mount Drive in Colab, then copy the existing prepared database with SQLite's backup API. Do not run `data`, `prepare`, or `embed` when resuming an already prepared dataset.

```python
from google.colab import drive
drive.mount("/content/drive")

import os, sqlite3
source = "/content/drive/MyDrive/master-thesis-outputs/results_recovered/colab/afhe.db"
local_dir = "/content/afhe_work/colab"
local_db = os.path.join(local_dir, "afhe.db")
os.makedirs(local_dir, exist_ok=True)

src = sqlite3.connect(source, timeout=60)
dst = sqlite3.connect(local_db, timeout=60)
src.backup(dst)
dst.close()
src.close()

check = sqlite3.connect(local_db)
assert check.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
check.close()
print("Working database ready:", local_db)
```

## 2. Run with automatic snapshots

```bash
python -m afhe tune --profile colab \
  --set paths.db_dir=/content/afhe_work \
  --backup-dir /content/drive/MyDrive/master-thesis-outputs/automatic_backups \
  --backup-interval 120
```

For final training, evaluation, analysis, and stats, use the same `--set paths.db_dir=...` and `--backup-dir ...` arguments. The CLI writes an immediate verified snapshot, then snapshots every 120 seconds, and writes a final snapshot on normal exit. Snapshots are created with SQLite's online backup API, checked with `PRAGMA integrity_check`, atomically published, and retained (latest 8).

The backup thread runs in the parent CLI process and can snapshot while an isolated training worker writes to the local DB. A hard Colab termination can prevent the final snapshot; periodic snapshots remain available. Training checkpoints are persisted after each epoch, so restoring a recent snapshot also restores the checkpoint present at that time.

## 3. Restore after a Colab disconnect

Run this after mounting Drive and before restarting the pipeline. It restores the newest verified snapshot into the local working database:

```python
import glob, os, sqlite3

backup_dir = "/content/drive/MyDrive/master-thesis-outputs/automatic_backups"
snapshots = sorted(glob.glob(os.path.join(backup_dir, "afhe_*.db")))
assert snapshots, "No automatic snapshots found"
local_db = "/content/afhe_work/colab/afhe.db"
os.makedirs(os.path.dirname(local_db), exist_ok=True)

# Verify candidates newest-first; skip any incomplete/unhealthy snapshot.
chosen = None
for candidate in reversed(snapshots):
    con = sqlite3.connect(candidate)
    try:
        if con.execute("PRAGMA integrity_check").fetchone()[0] == "ok":
            chosen = candidate
            con.close()
            break
    except sqlite3.DatabaseError:
        pass
    finally:
        try: con.close()
        except Exception: pass

assert chosen, "No healthy snapshot found"
src = sqlite3.connect(chosen, timeout=60)
dst = sqlite3.connect(local_db, timeout=60)
src.backup(dst)
dst.close()
src.close()
print("Restored:", chosen)
```

Then rerun the same pipeline command. Completed runs are idempotently skipped when their run keys match; interrupted epoch-level work can continue from its saved checkpoint.

## Notes

- Keep the original Drive database and a separate known-good backup unchanged.
- Do not let two independent pipeline commands write to the same database simultaneously.
- The periodic snapshot is a recovery point, not a way to keep a Colab runtime alive. Colab may still terminate sessions due to platform limits.
- A local VM database is lost when the VM is deleted; recovery depends on the verified Drive snapshots.
