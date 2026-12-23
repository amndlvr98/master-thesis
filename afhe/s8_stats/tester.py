"""Paired tests on the arrays of `Evidence`; the stored ones (the endpoints) are collected in `Tester.tests`."""
import numpy as np
from .inference import align, holm, noninferiority, superiority


class Tester:
    """Owns the bootstrap settings (stats.bootstrap / alpha / delta_rel) and one random generator, so every test of a run is reproducible and paired."""
    def __init__(self, ev, cfg):
        self.ev, S = ev, cfg.stats
        self.B, self.alpha, self.delta = S.bootstrap, S.alpha, S.delta_rel
        self.rng = np.random.default_rng(cfg.seed)
        self.tests = []

    def _result(self, a, b, segment, kind="sup", weight=None, delta=None):
        """Test of arrays a, b [seeds, users] over the users of `segment` ('warm_macro' = all users with the macro weights). Segment endpoints
        resample item clusters (users with the same target item). -> (result dict, mean of b) or None when the segment is empty."""
        ev = self.ev
        a, b = align(a, b)
        mask = ev.masks["all" if segment == "warm_macro" else segment]
        if not mask.any():
            return None
        w = ev.macro_weight if segment == "warm_macro" else weight
        a, b = a[:, mask], b[:, mask]
        if w is not None:
            a, b = a * w[mask], b * w[mask]
        cluster = None if segment in ("all", "warm", "warm_macro") else ev.target[mask]
        if kind == "sup":
            return superiority(a, b, cluster, self.B, self.rng, self.alpha), float(b.mean())
        return noninferiority(a, b, cluster, self.B, self.rng, delta or self.delta, self.alpha), float(b.mean())

    def unstored(self, a, b, segment, kind="sup"):
        """Like `paired`, but the result is only returned (hypothesis evidence)."""
        r = self._result(a, b, segment, kind)
        return None if r is None else r[0]

    def paired(self, endpoint, family, model, base, a, b, metric, segment, kind="sup", weight=None, delta=None):
        """A stored test of arrays a vs b; -> the test row (dict) or None. delta overrides the margin of a non-inferiority test (guardrails)."""
        r = self._result(a, b, segment, kind, weight, delta)
        if r is None:
            return None
        res, base_mean = r
        rel = res["estimate"] / base_mean if kind == "sup" and base_mean else None
        row = {"endpoint": endpoint, "family": family, "model": model, "baseline": base, "metric": metric, "segment": segment, **res, "p_holm": None, "p_bh": None,
               "verdict": "", "detail": {"relative_gain": rel, "delta": (delta or self.delta) if kind == "ni" else None}}
        self.tests.append(row)
        return row

    def compare(self, endpoint, family, model, base, metric, segment, kind="sup", weight=None, delta=None):
        """A stored test of `model` vs `base` on a metric; None when a model was not evaluated."""
        a, b = self.ev.metric(model, metric), self.ev.metric(base, metric)
        return None if a is None or b is None else self.paired(endpoint, family, model, base, a, b, metric, segment, kind, weight, delta)

    def vs_each(self, model, others, metric, segments):
        """Unstored superiority results of `model` against each of `others` on each segment; None when a model was not evaluated."""
        out = []
        for other in others:
            a, b = self.ev.metric(model, metric), self.ev.metric(other, metric)
            if a is None or b is None:
                return None
            out += [self.unstored(a, b, s) for s in segments]
        return out

    def holm(self, tests, passed):
        """Holm correction over one family of stored tests; `passed(test)` names the verdict of a test that survives."""
        tests = [t for t in tests if t]
        for t, adjusted in zip(tests, holm([t["p"] for t in tests])):
            t["p_holm"] = adjusted
            t["verdict"] = passed(t) if adjusted < self.alpha else "not shown"
