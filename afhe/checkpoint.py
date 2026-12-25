"""RESUMABLE JOBS  -  one place that saves, loads and drops checkpoints (table `ckpt`: key, epoch, data).
A long job is a tree of steps with hierarchical keys: a staged run `K` has `K/base`, `K/f0 ... K/fN`, `K/gate/cv0 ... K/gate/final`, `K/refit`. Every step saves its own state
(model / optimiser / bookkeeping, plus the position inside the step) after each epoch and, for long epochs, every few batches; a finished step saves `done` and is skipped on restart.
Properties: a save is one atomic SQLite upsert (a crash leaves the previous checkpoint intact); an unreadable or incompatible checkpoint is ignored with a warning (the step restarts)
instead of crashing the run; payloads written before this module existed (no `format` key) stay readable; checkpoints are dropped together with the key prefix when the run is stored."""
import io
import torch

FORMAT = 2


class Checkpoints:
    """The checkpoints of one step (`key`) and its children. With db or key None everything is a no-op, so callers need no `if db` branches."""
    def __init__(self, db, key, log=None):
        self.db, self.key, self.log = db, key, log

    @property
    def enabled(self):
        return self.db is not None and bool(self.key)

    def child(self, name):
        return Checkpoints(self.db, f"{self.key}/{name}" if self.enabled else None, self.log)

    def save(self, payload, epoch):
        if not self.enabled:
            return
        buf = io.BytesIO()
        torch.save({"format": FORMAT, **payload}, buf)
        self.db.run("INSERT OR REPLACE INTO ckpt(key, epoch, data) VALUES (?,?,?)", (self.key, int(epoch), buf.getvalue()))
        self.db.commit()

    def load(self, map_location="cpu"):
        """-> the saved payload, or None when there is none or it cannot be used."""
        if not self.enabled:
            return None
        row = self.db.one("SELECT data FROM ckpt WHERE key=?", (self.key,))
        if row is None:
            return None
        try:
            payload = torch.load(io.BytesIO(row["data"]), map_location=map_location)
            if payload.get("format", 1) > FORMAT:
                raise ValueError(f"checkpoint format {payload['format']} is newer than this code ({FORMAT})")
            return payload
        except Exception as exc:                  # corrupt blob, version drift: restart the step rather than the whole run
            if self.log:
                self.log.warn(f"ignoring the unreadable checkpoint {self.key}: {exc}")
            return None

    def drop(self):
        if self.enabled:
            self.db.run("DELETE FROM ckpt WHERE key=? OR key LIKE ?", (self.key, self.key + "/%"))
            self.db.commit()
