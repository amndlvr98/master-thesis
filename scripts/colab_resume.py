"""Restore the newest healthy Drive snapshot, then resume an AFHE pipeline command.

Colab usage (after mounting Google Drive):
    !python scripts/colab_resume.py

Defaults to `tune`. Use --command train/eval/analyze/stats to run another stage.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile


DEFAULT_BACKUP_DIR = Path(
    "/content/drive/MyDrive/master-thesis-outputs/automatic_backups"
)
DEFAULT_DB_DIR = Path("/content/afhe_work")


def healthy_snapshot(path: Path) -> bool:
    """Return True only for a readable, internally consistent AFHE database."""
    con = None
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=60)
        if con.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            return False
        tables = {
            row[0]
            for row in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        return {"config", "stage", "runs"}.issubset(tables)
    except sqlite3.Error:
        return False
    finally:
        if con is not None:
            con.close()


def restore_latest(backup_dir: Path, local_db: Path) -> Path:
    candidates = sorted(
        backup_dir.glob("afhe_*.db"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No afhe_*.db snapshots found in {backup_dir}")

    selected = next((p for p in candidates if healthy_snapshot(p)), None)
    if selected is None:
        raise RuntimeError(f"No healthy AFHE snapshot found in {backup_dir}")

    local_db.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix="afhe_restore_", suffix=".db", dir=local_db.parent
    )
    os.close(fd)
    temp_db = Path(temp_name)

    src = dst = None
    try:
        src = sqlite3.connect(f"file:{selected}?mode=ro", uri=True, timeout=60)
        dst = sqlite3.connect(str(temp_db), timeout=60)
        src.backup(dst)
        check = dst.execute("PRAGMA integrity_check").fetchone()[0]
        if check != "ok":
            raise RuntimeError(f"Restored copy failed integrity_check: {check}")
        run_count = dst.execute(
            "SELECT COUNT(*) FROM runs WHERE status='done'"
        ).fetchone()[0]
        stages = dst.execute(
            "SELECT name, status FROM stage ORDER BY name"
        ).fetchall()
        print(f"Verified snapshot: {selected.name}")
        print(f"Completed runs in snapshot: {run_count}")
        print(f"Stage markers: {stages}")
    finally:
        if dst is not None:
            dst.close()
        if src is not None:
            src.close()

    # No pipeline process should be writing while this helper is running.
    for suffix in ("-wal", "-shm"):
        sidecar = Path(str(local_db) + suffix)
        if sidecar.exists():
            sidecar.unlink()
    os.replace(temp_db, local_db)
    print(f"Restored working database: {local_db}")
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--command",
        choices=("tune", "train", "eval", "analyze", "stats"),
        default="tune",
    )
    parser.add_argument("--profile", default="colab")
    parser.add_argument("--backup-dir", type=Path, default=DEFAULT_BACKUP_DIR)
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR)
    parser.add_argument("--backup-interval", type=int, default=300)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    if not args.backup_dir.is_dir():
        raise FileNotFoundError(
            f"Backup directory not found: {args.backup_dir}. "
            "Mount Google Drive in Colab first."
        )
    if args.backup_interval <= 0:
        parser.error("--backup-interval must be positive")

    local_db = args.db_dir / args.profile / "afhe.db"
    restore_latest(args.backup_dir, local_db)

    command = [
        sys.executable,
        "-m",
        "afhe",
        args.command,
        "--profile",
        args.profile,
        "--set",
        f"paths.db_dir={args.db_dir}",
        "--backup-dir",
        str(args.backup_dir),
        "--backup-interval",
        str(args.backup_interval),
    ]
    print("Starting:", " ".join(command), flush=True)
    return subprocess.run(command, cwd=repo_root, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
