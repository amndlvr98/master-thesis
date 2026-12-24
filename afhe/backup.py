"""SQLite snapshots for long runs on a machine that can disappear (Colab). Standard library only.
  snapshot()        one verified copy of a live database (SQLite online backup API: consistent while workers write; PRAGMA integrity_check; published atomically)
  AutoBackup        an immediate snapshot, then one every `interval` seconds from a daemon thread, and a final one on a normal exit
  restore_latest()  the newest HEALTHY snapshot becomes the working database; refuses to replace a local database that is at least as far along (unless overwrite)
Keep the working database on the VM's local disk and the snapshots on Google Drive; never run SQLite directly on a Drive mount."""
import os
import sqlite3
import tempfile
import threading
import time
from pathlib import Path

PATTERN = "afhe_*.db"
REQUIRED_TABLES = {"config", "stage", "runs"}


def _timestamp():
    return time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns() % 1_000_000_000:09d}"      # sortable, unique within a process


def snapshots(directory):
    """Existing snapshots, oldest first (the name carries the time)."""
    return sorted(Path(directory).glob(PATTERN), key=lambda p: p.name)


def snapshot(db_path, directory, keep=3):
    """Write a verified snapshot of `db_path` into `directory` and keep only the newest `keep` snapshots. -> the snapshot path."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"afhe_{_timestamp()}.db"
    temp = target.with_suffix(".db.tmp")
    src, dst = sqlite3.connect(db_path, timeout=60), sqlite3.connect(temp, timeout=60)
    try:
        src.execute("PRAGMA busy_timeout=60000")
        src.backup(dst, pages=256, sleep=0.05)
        check = dst.execute("PRAGMA integrity_check").fetchone()[0]
        if check != "ok":
            raise sqlite3.DatabaseError(f"backup integrity_check failed: {check}")
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    finally:
        dst.close()
        src.close()
    os.replace(temp, target)                                  # a reader never sees a half-written snapshot
    for old in snapshots(directory)[:-max(1, int(keep))]:
        old.unlink(missing_ok=True)
    for stale in directory.glob(PATTERN + ".tmp"):            # left behind by a crash during an earlier snapshot
        if time.time() - stale.stat().st_mtime > 3600:
            stale.unlink(missing_ok=True)
    return target


def healthy(path):
    """True only for a readable, internally consistent AFHE database."""
    con = None
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=60)
        if con.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            return False
        return REQUIRED_TABLES <= {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    except sqlite3.Error:
        return False
    finally:
        if con is not None:
            con.close()


def progress(path):
    """(finished runs, checkpoint rows) of a database: how far along it is."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=60)
    try:
        runs = con.execute("SELECT COUNT(*) FROM runs WHERE status='done'").fetchone()[0]
        try:
            ckpt = con.execute("SELECT COUNT(*) FROM ckpt").fetchone()[0]
        except sqlite3.Error:
            ckpt = 0
        return runs, ckpt
    finally:
        con.close()


def restore_latest(directory, local_db, overwrite=False, say=print):
    """Copy the newest healthy snapshot of `directory` to `local_db`. No process may write to `local_db` meanwhile.
    A local database that already has at least as many finished runs and checkpoints as the snapshot is kept (RuntimeError) unless overwrite=True:
    after a short disconnect the local copy is usually the newer one. -> the snapshot path."""
    candidates = snapshots(directory)[::-1]
    if not candidates:
        raise FileNotFoundError(f"no {PATTERN} snapshot in {directory}")
    chosen = next((p for p in candidates if healthy(p)), None)
    if chosen is None:
        raise RuntimeError(f"no healthy snapshot in {directory} ({len(candidates)} checked)")
    local_db = Path(local_db)
    if local_db.exists() and not overwrite and healthy(local_db) and progress(local_db) >= progress(chosen):
        raise RuntimeError(f"the local database {local_db} is at least as far along as {chosen.name} {progress(local_db)} >= {progress(chosen)}; use --force to replace it anyway")
    local_db.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix="afhe_restore_", suffix=".db", dir=local_db.parent)
    os.close(fd)
    temp = Path(temp_name)
    src = dst = None
    try:
        src, dst = sqlite3.connect(f"file:{chosen}?mode=ro", uri=True, timeout=60), sqlite3.connect(temp, timeout=60)
        src.backup(dst)
        check = dst.execute("PRAGMA integrity_check").fetchone()[0]
        if check != "ok":
            raise RuntimeError(f"restored copy failed integrity_check: {check}")
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    finally:
        for con in (dst, src):
            if con is not None:
                con.close()
    for sidecar in ("-wal", "-shm"):                          # leftovers of the database being replaced
        Path(str(local_db) + sidecar).unlink(missing_ok=True)
    os.replace(temp, local_db)
    runs, ckpt = progress(local_db)
    say(f"restored {chosen.name} -> {local_db} ({runs} finished runs, {ckpt} checkpoints)")
    return chosen


class AutoBackup:
    """Periodic verified snapshots of a live database. Use as a context manager or call start() / stop()."""
    def __init__(self, db_path, directory, interval=300, keep=3, say=print):
        self.db_path, self.directory, self.interval, self.keep, self.say = db_path, directory, max(15.0, float(interval)), keep, say
        self._stop, self._thread = threading.Event(), None

    def start(self):
        snapshot(self.db_path, self.directory, self.keep)
        self._thread = threading.Thread(target=self._loop, name="afhe-db-backup", daemon=True)
        self._thread.start()
        self.say(f"[afhe] automatic SQLite backups every {self.interval:g}s -> {self.directory} (newest {self.keep} kept)")
        return self

    def _loop(self):
        while not self._stop.wait(self.interval):
            try:
                self.say(f"[afhe] verified database backup: {snapshot(self.db_path, self.directory, self.keep)}")
            except Exception as exc:                          # a failed snapshot must never stop the run
                self.say(f"[afhe] WARNING: automatic database backup failed: {exc}")

    def stop(self, final=True):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if final and self._thread is not None:
            self.say(f"[afhe] final verified database backup: {snapshot(self.db_path, self.directory, self.keep)}")

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop(final=exc[0] is None)
