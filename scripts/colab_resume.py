"""Restore the newest healthy Drive snapshot, then resume an AFHE pipeline command (Colab, after mounting Google Drive):
    !python scripts/colab_resume.py                       # tune
    !python scripts/colab_resume.py --command train       # or eval / analyze / stats / diagnose
Thin wrapper: the logic lives in afhe/backup.py (python -m afhe restore does the restore step alone)."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from afhe import backup  # noqa: E402

DEFAULT_BACKUP_DIR = Path("/content/drive/MyDrive/master-thesis-outputs/automatic_backups")
DEFAULT_DB_DIR = Path("/content/afhe_work")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--command", choices=("tune", "train", "eval", "analyze", "stats", "diagnose"), default="tune")
    ap.add_argument("--profile", default="colab")
    ap.add_argument("--backup-dir", type=Path, default=DEFAULT_BACKUP_DIR)
    ap.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR, help="working directory of the database on the VM's local disk")
    ap.add_argument("--backup-interval", type=float, default=300)
    ap.add_argument("--force", action="store_true", help="replace the local database even if it is as far along as the snapshot")
    ap.add_argument("--set", nargs="*", default=[], metavar="K=V", help="further configuration overrides passed to the command")
    args = ap.parse_args()
    if not args.backup_dir.is_dir():
        sys.exit(f"backup directory not found: {args.backup_dir}. Mount Google Drive first.")
    local_db = args.db_dir / args.profile / "afhe.db"
    try:
        backup.restore_latest(args.backup_dir, local_db, overwrite=args.force)
    except RuntimeError as e:                    # a local database that is already further along is kept: continue with it
        print(f"keeping the local database: {e}")
    command = [sys.executable, "-m", "afhe", args.command, "--profile", args.profile, "--set", f"paths.db_dir={args.db_dir}", *args.set,
               "--backup-dir", str(args.backup_dir), "--backup-interval", str(args.backup_interval)]
    print("starting:", " ".join(command), flush=True)
    return subprocess.run(command, cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
