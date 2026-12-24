"""Snapshot, retention, health check and restore of afhe/backup.py (standard library + the Db class)."""
import sqlite3
import pytest
from afhe import backup
from afhe.db import Db


def _db(tmp_path, runs=0):
    db = Db(str(tmp_path / "work" / "afhe.db"))
    for i in range(runs):
        db.run("INSERT INTO runs(id, name, variant, kind, seed, status) VALUES (?,?,?,?,?,?)", (i + 1, "r", "v", "final", i, "done"))
    db.commit()
    return db


def test_snapshot_is_verified_and_retention_keeps_the_newest(tmp_path):
    db = _db(tmp_path, runs=2)
    paths = [backup.snapshot(db.path, tmp_path / "drive", keep=2) for _ in range(4)]
    kept = backup.snapshots(tmp_path / "drive")
    assert kept == sorted(paths)[-2:] and all(backup.healthy(p) for p in kept)
    assert backup.progress(kept[-1]) == (2, 0) and not list((tmp_path / "drive").glob("*.tmp"))


def test_unhealthy_snapshots_are_skipped_on_restore(tmp_path):
    db = _db(tmp_path, runs=3)
    good = backup.snapshot(db.path, tmp_path / "drive", keep=5)
    bad = good.with_name("afhe_99999999_999999_999999999.db")          # newest by name, but not a database
    bad.write_bytes(b"not sqlite")
    target = tmp_path / "vm" / "afhe.db"
    assert backup.restore_latest(tmp_path / "drive", target, say=lambda *_: None) == good
    assert backup.progress(target)[0] == 3


def test_restore_keeps_a_local_database_that_is_further_along(tmp_path):
    db = _db(tmp_path, runs=1)
    snap = backup.snapshot(db.path, tmp_path / "drive")
    db.run("INSERT INTO runs(id, name, variant, kind, seed, status) VALUES (9, 'r', 'v', 'final', 9, 'done')")
    db.commit()
    with pytest.raises(RuntimeError, match="at least as far along"):
        backup.restore_latest(tmp_path / "drive", db.path, say=lambda *_: None)
    assert backup.restore_latest(tmp_path / "drive", db.path, overwrite=True, say=lambda *_: None) == snap
    assert backup.progress(db.path)[0] == 1


def test_auto_backup_writes_an_immediate_and_a_final_snapshot(tmp_path):
    db = _db(tmp_path)
    with backup.AutoBackup(db.path, tmp_path / "drive", interval=3600, keep=5, say=lambda *_: None):
        assert len(backup.snapshots(tmp_path / "drive")) == 1
    assert len(backup.snapshots(tmp_path / "drive")) == 2


def test_missing_snapshots_are_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        backup.restore_latest(tmp_path / "empty", tmp_path / "x.db")
    sqlite3.connect(tmp_path / "x.db").close()
