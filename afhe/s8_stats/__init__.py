"""STAGE 8  STATS  (thesis 7.15, 7.18-7.19)   inference on seed-level, per-user metrics read from the database
Two-level bootstrap (`stats.bootstrap` resamples): the seeds are resampled with replacement, then the users; segment endpoints resample ITEM CLUSTERS (all users
whose target is the same item) because targets on one item are not independent. Paired: every model sees the same resamples. The strongest baseline of every
endpoint is chosen on VALIDATION among all plain baselines and their +P / +C / +B views; the proposed model is evaluated at its validation-chosen gamma*.
  P1  Sparse Recall@50                       afhe > strongest baseline            superiority     \\
  P2  Cold Recall@20 in the cold-only pool   afhe > strongest baseline            superiority      } Holm over P1, P2, P4
  P4  routing regret on Sparse targets       learned gate < count-rule gate       superiority     /
  P3  overall NDCG@10 and warm-macro NDCG@10 afhe >= strongest baseline * (1 - d) non-inferiority, intersection-union (both at alpha, no correction)
  ACC1-3  accuracy track: afhe_acc vs the strongest baseline (overall NDCG@10, vs SASRec, Recall@10), Holm
  H1-H23  hypotheses (computed ones from the same arrays; the rest are listed with the reason they need other data), ablation deltas: exploratory, Benjamini-Hochberg
Also stored: pairwise Pareto dominance on (overall NDCG@10, Sparse Recall@50) (`dominance`), warm-up curves / history-length strata (`strata`).
Modules: inference (pure statistics), evidence (what is read from the database), tester (paired tests), endpoints, hypotheses, descriptive."""
import json
import time
from ..config import fingerprint
from ..data import load_data
from ..progress import fmt_time
from . import descriptive, endpoints, hypotheses, tournament
from .evidence import Evidence
from .inference import bh, boot_stat, holm, noninferiority, superiority
from .tester import Tester

__all__ = ["bh", "boot_stat", "holm", "noninferiority", "superiority", "run"]


def run(cfg, db, log, force=False):
    t0, data = time.time(), load_data(db, cfg)
    ev = Evidence(cfg, db, data)
    tester = Tester(ev, cfg)
    ref = endpoints.primary(ev, tester, log)
    endpoints.accuracy(ev, tester, log)
    endpoints.ablations(ev, tester)
    models, dominance_rows = descriptive.dominance(ev, tester)
    verdicts = hypotheses.evaluate(ev, tester, ref, models, dominance_rows)
    strata = descriptive.strata(ev, models)
    wins, standings = tournament.run(ev, tester)
    taxonomy = descriptive.taxonomy(ev, [v for v in cfg.stats.taxonomy_models if ev.has(v)])
    cv = descriptive.seed_noise(ev)
    delta = cfg.stats.delta_rel
    if cv and 2 * max(cv.values()) > 100 * delta:
        log.warn(f"twice the seed-to-seed variation of overall NDCG@10 ({2 * max(cv.values()):.1f}%) exceeds the margin {delta:.1%}: enlarge the margin or the number of seeds BEFORE reading P3 (thesis 7.15)")
    tests = tester.tests
    with db.tx():
        for table in ("tests", "hypotheses", "dominance", "strata", "taxonomy", "winmatrix", "tournament"):
            db.run(f"DELETE FROM {table} WHERE data_id=?", (data.id,))
        db.many("INSERT INTO tests(endpoint, family, model, baseline, metric, segment, n, estimate, ci_lo, ci_hi, p, p_holm, p_bh, verdict, detail, data_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [(x["endpoint"], x["family"], x["model"], x["baseline"], x["metric"], x["segment"], x["n"], x["estimate"], x["ci_lo"], x["ci_hi"], x["p"], x["p_holm"], x["p_bh"],
                  x["verdict"], json.dumps(x["detail"]), data.id) for x in tests])
        db.many("INSERT INTO hypotheses(id, statement, verdict, evidence, data_id) VALUES (?,?,?,?,?)", [(*h, data.id) for h in verdicts])
        db.many("INSERT INTO dominance(model, other, d_all, lo_all, d_sparse, lo_sparse, dominates, data_id) VALUES (?,?,?,?,?,?,?,?)", [(*d, data.id) for d in dominance_rows])
        db.many("INSERT INTO strata(model, kind, key, metric, value, n, data_id) VALUES (?,?,?,?,?,?,?)", [(*s, data.id) for s in strata])
        db.many("INSERT INTO taxonomy(data_id, model, cls, share, n) VALUES (?,?,?,?,?)", [(data.id, *x) for x in taxonomy])
        db.many("INSERT INTO winmatrix(data_id, model, other, diff, lo, hi, p_holm, outcome) VALUES (?,?,?,?,?,?,?,?)", [(data.id, *x) for x in wins])
        db.many("INSERT INTO tournament(data_id, model, copeland, bt, bt_lo, bt_hi, mean_rank, top_tier) VALUES (?,?,?,?,?,?,?,?)", [(data.id, *x) for x in standings])
    db.stage_finish("stats", fingerprint(cfg, "stats", extra=data.id), time.time() - t0,
                    {"tests": len(tests), "strongest": ref, "hypotheses": {h[0]: h[2] for h in verdicts}, "seed_cv_pct": cv, "delta_rel": delta, "bootstrap": cfg.stats.bootstrap})
    for hid, text, verdict, evidence in verdicts:
        log.info(f"{hid} {verdict}: {text}" + (f" | {evidence}" if evidence else ""))
    log.info(f"statistics finished: {len(tests)} tests in {fmt_time(time.time() - t0)}")
