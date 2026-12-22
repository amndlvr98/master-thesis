"""Seed-level, per-user evidence of every evaluated model, read lazily from the database (test ranks, validation metrics)."""
import numpy as np
from ..db import from_blob
from ..metrics import macro_weights, per_user, segment_masks


def view(name):
    """'sasrec+P' -> ('sasrec', '_p'): a baseline with its prior / cold-offset / count-penalty item term (s6_eval views)."""
    variant, _, kind = name.partition("+")
    return variant, (f"_{kind.lower()}" if kind else "")


def load_ranks(db, name, data_id, split="test", tag=""):
    """(test-user indices, ranks [seeds, users]) of a model or view; tag '' = full catalog, '@cold' = cold-only pool, '@L|@M|@G' = single expert."""
    variant, suffix = view(name)
    rows = db.all("SELECT k.idx, k.ranks FROM runs r JOIN ranks k ON k.run_id = r.id WHERE r.kind='final' AND r.status='done' AND r.data_id=? AND r.variant=? "
                  "AND k.split=? ORDER BY r.seed", (data_id, variant, f"{split}{suffix}{tag}"))
    if not rows:
        return None
    idx = from_blob(rows[0]["idx"])
    assert all((from_blob(r["idx"]) == idx).all() for r in rows), f"{name}: seeds were evaluated on different test users"
    return idx, np.stack([from_blob(r["ranks"]) for r in rows]).astype(np.float64)


def val_score(db, name, data_id, metric, segment):
    """Mean over seeds of a VALIDATION metric of a model or view ('cold:recall@20' = cold-only pool); None when missing."""
    variant, suffix = view(name)
    cold = metric.startswith("cold:")
    return db.scalar("SELECT AVG(m.value) FROM metrics m JOIN runs r ON r.id = m.run_id WHERE r.variant=? AND r.kind='final' AND r.status='done' AND r.data_id=? "
                     "AND m.split=? AND m.segment=? AND m.metric=?", (variant, data_id, f"val{suffix}{'_coldpool' if cold else ''}", segment, metric[5:] if cold else metric))


class Evidence:
    """Everything the tests read. All arrays follow the order of the evaluated test users (`idx`): `target` item, `history_length`, `segment` id, boolean
    `masks` per segment name (+ all, warm, sparse), `macro_weight` (warm-macro weights), `cold_target` (target has no training interaction)."""
    def __init__(self, cfg, db, data):
        self.cfg, self.db, self.data, p = cfg, db, data, data.p
        self._ranks, self._metrics = {}, {}
        first = db.scalar("SELECT r.variant FROM runs r JOIN ranks k ON k.run_id = r.id WHERE r.kind='final' AND r.data_id=? LIMIT 1", (data.id,))
        assert first, "no evaluated runs for the current data; run:  python -m afhe eval"
        self.idx = self.ranks(first)[0]
        self.target = np.array([p.test[i][2] for i in self.idx])
        self.history_length = np.array([len(p.test[i][1]) for i in self.idx])
        self.segment = p.segment[self.target]
        self.masks = segment_masks(self.segment)
        self.macro_weight = macro_weights(self.segment)
        self.cold_target = p.counts[self.target] == 0

    def ranks(self, name, tag=""):
        if (name, tag) not in self._ranks:
            r = self._ranks[(name, tag)] = load_ranks(self.db, name, self.data.id, "test", tag)
            if r is not None and getattr(self, "idx", None) is not None:
                assert (r[0] == self.idx).all(), "variants were evaluated on different test users; re-run eval"
        return self._ranks[(name, tag)]

    def has(self, *names):
        return all(self.ranks(n) is not None for n in names)

    def metric(self, name, metric):
        """[seeds, users] per-user metric of a model ('cold:recall@20' = rank inside the cold-only pool); None when the model was not evaluated."""
        if (name, metric) not in self._metrics:
            cold = metric.startswith("cold:")
            r = self.ranks(name, "@cold" if cold else "")
            self._metrics[(name, metric)] = None if r is None else np.stack([per_user(x, metric[5:] if cold else metric) for x in r[1]])
        return self._metrics[(name, metric)]

    def scalar(self, name, segment, metric, split="test"):
        """Mean over seeds of a stored metric row of a model or view (exposure, coverage ...); None when missing."""
        variant, suffix = view(name)
        return self.db.scalar("SELECT AVG(m.value) FROM metrics m JOIN runs r ON r.id = m.run_id WHERE r.variant=? AND r.kind='final' AND r.status='done' AND r.data_id=? "
                              "AND m.split=? AND m.segment=? AND m.metric=?", (variant, self.data.id, f"{split}{suffix}", segment, metric))

    def baseline_pool(self):
        """Plain baselines and their +P / +C / +B views that were evaluated: the candidates of every 'strongest baseline'."""
        S = self.cfg.stats
        names = S.best_baseline_from + [f"{v}+{k.upper()}" for k, models in self.cfg.eval.adjust.items() for v in models]
        return [v for v in dict.fromkeys(names) if self.has(v)]

    def strongest(self, metric, segment, names=None):
        """The best of `names` (default: the baseline pool) by the VALIDATION value of a metric on a segment (never test)."""
        scores = {v: val_score(self.db, v, self.data.id, metric, segment) for v in (names or self.baseline_pool())}
        scores = {v: x for v, x in scores.items() if x is not None}
        return max(scores, key=scores.get) if scores else None
