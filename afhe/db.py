"""SQLite store: the single home of config snapshots, logs, data, runs, metrics and models (standard library only).
The schema is versioned: MIGRATIONS[i] is applied once; later stages append their tables as new migrations."""
import hashlib, io, json, os, sqlite3, threading, time
from contextlib import contextmanager
import numpy as np

STAGE_ORDER = ("data", "protocol", "embed", "tune", "train", "eval", "analyze", "stats")  # a finished stage makes later ones stale

MIGRATIONS = [
    """
    CREATE TABLE config(id INTEGER PRIMARY KEY, hash TEXT UNIQUE, created TEXT, json TEXT);
    CREATE TABLE stage(name TEXT PRIMARY KEY, status TEXT, input_hash TEXT, finished TEXT, seconds REAL, info TEXT);
    CREATE TABLE log(id INTEGER PRIMARY KEY, ts TEXT, stage TEXT, level TEXT, msg TEXT, run_id INTEGER);
    CREATE TABLE users(user INTEGER PRIMARY KEY, raw_id TEXT, n_train INTEGER);
    CREATE TABLE items(item INTEGER PRIMARY KEY, asin TEXT, title TEXT, brand TEXT, categories TEXT, description TEXT,
                       text TEXT, n_tokens INTEGER, role TEXT, n_train INTEGER, segment TEXT);
    CREATE TABLE interactions(user INTEGER, item INTEGER, ts INTEGER, PRIMARY KEY(user, item));
    CREATE INDEX ix_interactions_user ON interactions(user, ts);
    CREATE TABLE embeddings(tag TEXT PRIMARY KEY, model TEXT, dim INTEGER, items_hash TEXT, created TEXT, info TEXT, data BLOB);
    """,
    """
    CREATE TABLE runs(id INTEGER PRIMARY KEY, name TEXT, variant TEXT, family TEXT, kind TEXT, seed INTEGER, trial INTEGER, config_id INTEGER,
                      hp TEXT, key TEXT, data_id TEXT, status TEXT, finished TEXT, seconds REAL, best_epoch INTEGER,
                      val_warm REAL, val_cold REAL, n_params INTEGER);
    CREATE INDEX ix_runs_key ON runs(key);
    CREATE INDEX ix_runs_variant ON runs(variant, kind, seed);
    CREATE TABLE epochs(run_id INTEGER, epoch INTEGER, loss REAL, val_warm REAL, val_cold REAL, seconds REAL, PRIMARY KEY(run_id, epoch));
    CREATE TABLE models(run_id INTEGER PRIMARY KEY, bytes INTEGER, data BLOB);
    CREATE TABLE best_hp(variant TEXT PRIMARY KEY, hp TEXT, objective REAL, trials INTEGER, data_id TEXT);
    """,
    """
    CREATE TABLE ranks(run_id INTEGER, split TEXT, idx BLOB, ranks BLOB, PRIMARY KEY(run_id, split));
    CREATE TABLE metrics(run_id INTEGER, split TEXT, segment TEXT, metric TEXT, value REAL, n INTEGER);
    CREATE INDEX ix_metrics ON metrics(run_id, split, segment, metric);
    CREATE TABLE gate(run_id INTEGER, grp TEXT, key TEXT, g_l REAL, g_m REAL, g_g REAL, var_l REAL, var_m REAL, var_g REAL, entropy REAL, n INTEGER);
    CREATE TABLE gate_items(run_id INTEGER PRIMARY KEY, branches TEXT, data BLOB);
    CREATE TABLE efficiency(variant TEXT PRIMARY KEY, run_id INTEGER, n_params INTEGER, train_sec_epoch REAL, ms_per_1000_pairs REAL,
                            ms_per_user_full REAL, gpu_mb REAL, device TEXT);
    CREATE TABLE tests(id INTEGER PRIMARY KEY, endpoint TEXT, family TEXT, model TEXT, baseline TEXT, metric TEXT, segment TEXT, n INTEGER,
                       estimate REAL, ci_lo REAL, ci_hi REAL, p REAL, p_holm REAL, verdict TEXT, detail TEXT, data_id TEXT);
    CREATE TABLE hypotheses(id TEXT PRIMARY KEY, statement TEXT, verdict TEXT, evidence TEXT, data_id TEXT);
    """,
    """
    CREATE TABLE ckpt(key TEXT PRIMARY KEY, epoch INTEGER, data BLOB);
    """,
    """
    CREATE TABLE operating(run_id INTEGER, view TEXT, gamma REAL, feasible INTEGER, ref TEXT, info TEXT, PRIMARY KEY(run_id, view));
    CREATE TABLE frontier(run_id INTEGER, view TEXT, split TEXT, gamma REAL, segment TEXT, metric TEXT, value REAL);
    CREATE INDEX ix_frontier ON frontier(run_id, view, split);
    """,
    """
    ALTER TABLE tests ADD COLUMN p_bh REAL;
    CREATE TABLE dominance(model TEXT, other TEXT, d_all REAL, lo_all REAL, d_sparse REAL, lo_sparse REAL, dominates INTEGER, data_id TEXT);
    CREATE TABLE strata(model TEXT, kind TEXT, key INTEGER, metric TEXT, value REAL, n INTEGER, data_id TEXT);
    """,
]


def to_blob(a):
    buf = io.BytesIO()
    np.save(buf, np.asarray(a), allow_pickle=False)
    return buf.getvalue()


def from_blob(b):
    return np.load(io.BytesIO(b), allow_pickle=False)


def db_path(cfg):
    return os.path.join(cfg.paths.db_dir, cfg.profile, "afhe.db")


class Db:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.path = path
        self.con = sqlite3.connect(path, timeout=60)  # worker processes share the file
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA busy_timeout=60000")
        self.con.execute("PRAGMA journal_mode=WAL")
        # FULL makes committed transactions durable across abrupt VM/process loss.
        # WAL is safe for concurrent readers/writers on local filesystems.
        self.con.execute("PRAGMA synchronous=FULL")
        self.con.execute("PRAGMA wal_autocheckpoint=1000")
        for v in range(self.con.execute("PRAGMA user_version").fetchone()[0], len(MIGRATIONS)):
            self.con.executescript(MIGRATIONS[v])
            self.con.execute(f"PRAGMA user_version={v + 1}")

    # ---- generic helpers
    def run(self, sql, args=()):
        return self.con.execute(sql, args)

    def many(self, sql, rows):
        self.con.executemany(sql, rows)

    def all(self, sql, args=()):
        return self.con.execute(sql, args).fetchall()

    def one(self, sql, args=()):
        return self.con.execute(sql, args).fetchone()

    def scalar(self, sql, args=()):
        r = self.one(sql, args)
        return None if r is None else r[0]

    def commit(self):
        self.con.commit()

    @contextmanager
    def tx(self):
        try:
            yield
            self.con.commit()
        except BaseException:
            self.con.rollback()
            raise

    def backup_to(self, directory, keep=3):
        """Create an atomic, integrity-checked SQLite snapshot in directory.

        Uses SQLite's online backup API (not a raw copy of the live DB/WAL files),
        so committed data is captured consistently while workers are writing.
        Retains only the newest ``keep`` snapshots named ``afhe_*.db``.
        """
        os.makedirs(directory, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns() % 1_000_000_000:09d}"
        target = os.path.join(directory, f"afhe_{stamp}.db")
        temp = target + ".tmp"
        src = sqlite3.connect(self.path, timeout=60)
        dst = sqlite3.connect(temp, timeout=60)
        try:
            src.execute("PRAGMA busy_timeout=60000")
            src.backup(dst, pages=256, sleep=0.05)
            result = dst.execute("PRAGMA integrity_check").fetchone()[0]
            if result != "ok":
                raise sqlite3.DatabaseError(f"backup integrity_check failed: {result}")
        except BaseException:
            dst.close()
            src.close()
            if os.path.exists(temp):
                os.remove(temp)
            raise
        else:
            dst.close()
            src.close()
        os.replace(temp, target)
        snapshots = sorted(
            os.path.join(directory, name) for name in os.listdir(directory)
            if name.startswith("afhe_") and name.endswith(".db")
        )
        for old in snapshots[:-max(1, int(keep))]:
            try:
                os.remove(old)
            except OSError:
                pass
        return target

    def start_auto_backup(self, directory, interval=120, keep=3):
        """Take an immediate snapshot, then snapshot every interval seconds."""
        self.backup_to(directory, keep=keep)
        self._backup_directory, self._backup_keep = directory, keep
        self._backup_stop = threading.Event()

        def worker():
            while not self._backup_stop.wait(max(15, float(interval))):
                try:
                    path = self.backup_to(directory, keep=keep)
                    print(f"[afhe] verified database backup: {path}", flush=True)
                except Exception as exc:
                    print(f"[afhe] WARNING: automatic database backup failed: {exc}", flush=True)

        self._backup_thread = threading.Thread(target=worker, name="afhe-db-backup", daemon=True)
        self._backup_thread.start()
        print(f"[afhe] automatic SQLite backups every {interval:g}s -> {directory}", flush=True)

    def stop_auto_backup(self, final=True):
        """Stop the backup worker and optionally write one final verified snapshot."""
        stop = getattr(self, "_backup_stop", None)
        thread = getattr(self, "_backup_thread", None)
        if stop is not None:
            stop.set()
        if thread is not None:
            thread.join()
        if final and getattr(self, "_backup_stop", None) is not None:
            path = self.backup_to(self._backup_directory, keep=self._backup_keep)
            print(f"[afhe] final verified database backup: {path}", flush=True)

    def close(self):
        """Close the SQLite connection."""
        self.con.close()

    # ---- config snapshots
    def save_config(self, cfg):
        blob = json.dumps({k: v for k, v in cfg.items() if k != "paths"}, sort_keys=True, default=str)
        h = hashlib.sha1(blob.encode()).hexdigest()[:10]
        with self.tx():
            self.run("INSERT OR IGNORE INTO config(hash, created, json) VALUES (?,?,?)", (h, time.strftime("%Y-%m-%d %H:%M:%S"), blob))
        return self.scalar("SELECT id FROM config WHERE hash=?", (h,))

    # ---- stage bookkeeping (idempotency + status)
    def stage_get(self, name):
        return self.one("SELECT * FROM stage WHERE name=?", (name,))

    def stage_done(self, name, input_hash):
        r = self.stage_get(name)
        return bool(r and r["status"] == "done" and r["input_hash"] == input_hash)

    def stage_info(self, name):
        r = self.stage_get(name)
        return json.loads(r["info"]) if r and r["info"] else {}

    def stage_finish(self, name, input_hash, seconds, info):
        with self.tx():
            self.run("INSERT OR REPLACE INTO stage VALUES (?,?,?,?,?,?)",
                     (name, "done", input_hash, time.strftime("%Y-%m-%d %H:%M:%S"), round(seconds, 1), json.dumps(info, default=str)))
            for s in STAGE_ORDER[STAGE_ORDER.index(name) + 1:]:
                self.run("UPDATE stage SET status='stale' WHERE name=? AND status='done'", (s,))
