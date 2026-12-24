"""CONFIRMATORY DISCIPLINE  (thesis 9.8, Appendix C)
  python -m afhe freeze [--tag]            write the freeze manifest (segment definitions, delta, endpoints and hypotheses with their status, baselines, search spaces, seeds, the gamma
                                           rule, the tier of every experiment) to docs/FREEZE_<profile>.md and the database, optionally as a git tag. Do it BEFORE any confirmatory run.
  python -m afhe deviation "what" --reason "why"   append to the deviation log docs/DEVIATIONS.md (every change after the freeze, with its reason)
  python -m afhe synthesis --profiles A,B,C        cross-data-set synthesis (7.21): P1-P4 per data set, H9 (the locked configuration keeps its advantage on the data sets it was
                                           not tuned on), Kendall tau of the accuracy rankings between data sets (H22). The first profile is the data set the model was tuned on."""
import hashlib
import json
import os
import subprocess
import time
import numpy as np
from . import config as C
from .db import Db, db_path
from .s8_stats.hypotheses import NOT_COMPUTED
from .s8_stats.inference import kendall_tau

CONFIRMATORY = ("P1", "P2", "P3", "P4", "H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8")      # everything else is exploratory (thesis 5.3, 9.8)


def tier_of(cfg, variant):
    return "core" if variant in cfg.tiers.core else "extended"


def config_hash(cfg):
    return hashlib.sha256(json.dumps(C.flat(cfg), sort_keys=True, default=str).encode()).hexdigest()[:16]


def _git(*args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def manifest(cfg):
    S, P = cfg.stats, cfg.protocol
    return {
        "profile": cfg.profile, "config_hash": config_hash(cfg), "git_commit": _git("rev-parse", "HEAD") or "(not a git checkout)",
        "segments": {"split": P.split, **dict(P.segments), "cold_frac": P.cold_frac, "val_cold_frac": P.val_cold_frac, "future_window": P.future_window},
        "margins": {"delta_rel": S.delta_rel, "delta_guard": S.delta_guard, "alpha": S.alpha, "bootstrap": S.bootstrap},
        "endpoints": {"P1": "Sparse Recall@50, superiority (Holm)", "P2": "Cold Recall@20 in the cold-only pool, superiority (Holm)", "P3": "overall + warm-macro NDCG@10, non-inferiority (intersection-union)",
                      "P4": f"routing regret on {S.p4_segment} targets vs {S.rule_gate}, superiority (Holm)", "multiplicity": "Holm over P1, P2, P4; BH for exploratory tests"},
        "hypotheses": {**{h: "confirmatory" if h in CONFIRMATORY else "exploratory" for h in [f"H{i}" for i in range(1, 24)]}, "not_computed_here": [h for h, *_ in NOT_COMPUTED]},
        "baselines": list(S.best_baseline_from), "views": {k: list(v) for k, v in cfg.eval.adjust.items()},
        "search": {"trials": cfg.tune.trials, "space": {k: list(v) for k, v in cfg.tune.space.items()}, "models": list(cfg.tune.models)},
        "seeds": list(cfg.train.seeds), "selection": f"{cfg.train.select}@{cfg.train.select_k} on validation", "refit": bool(cfg.train.refit),
        "gamma_rule": {"grid": list(cfg.eval.gammas), "bootstrap": cfg.eval.gamma_bootstrap, "accuracy_objective": list(cfg.eval.accuracy_gamma)},
        "tiers": {v: tier_of(cfg, v) for v in cfg.train.variants},
    }


def freeze(cfg, db, tag=False):
    m, ts = manifest(cfg), time.strftime("%Y-%m-%d %H:%M:%S")
    with db.tx():
        db.run("INSERT INTO freeze(ts, profile, config_hash, git_commit, manifest) VALUES (?,?,?,?,?)", (ts, cfg.profile, m["config_hash"], m["git_commit"], json.dumps(m)))
    path = os.path.join("docs", f"FREEZE_{cfg.profile.replace('+', '_')}.md")
    lines = [f"# Freeze manifest - profile `{cfg.profile}`", "", f"Written {ts}; configuration hash `{m['config_hash']}`; git commit `{m['git_commit']}`.",
             "Every change after this point goes into docs/DEVIATIONS.md with its reason (thesis 9.8).", "", "```json", json.dumps(m, indent=1), "```", ""]
    os.makedirs("docs", exist_ok=True)
    open(path, "w", encoding="utf-8").write("\n".join(lines))
    if tag and m["git_commit"][0] != "(":
        _git("tag", "-f", f"confirmatory-freeze-{cfg.profile.replace('+', '-')}")
    return path, m["config_hash"]


def deviation(cfg, db, text, reason):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    frozen = db.scalar("SELECT MAX(ts) FROM freeze WHERE profile=?", (cfg.profile,))
    with db.tx():
        db.run("INSERT INTO deviations(ts, profile, config_hash, text, reason) VALUES (?,?,?,?,?)", (ts, cfg.profile, config_hash(cfg), text, reason))
    path = os.path.join("docs", "DEVIATIONS.md")
    new = not os.path.exists(path)
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write("# Deviation log\n\nEvery change after the freeze of a profile, with the reason (thesis 9.8).\n\n| Time | Profile | Config hash | Change | Reason |\n| :-- | :-- | :-- | :-- | :-- |\n")
        f.write(f"| {ts} | {cfg.profile} | `{config_hash(cfg)}` | {text} | {reason} |\n")
    return path, frozen


def synthesis(config, profiles, out=None):
    """Compare the profiles' databases. The first profile is the data set the configuration was tuned on."""
    rows, models, endpoints = [], {}, {}
    for prof in profiles:
        cfg = C.load(config, prof, None, [])
        if not os.path.exists(db_path(cfg)):
            rows.append(f"- `{prof}`: no database ({db_path(cfg)})")
            continue
        db = Db(db_path(cfg))
        endpoints[prof] = db.all("SELECT endpoint, segment, model, baseline, estimate, ci_lo, ci_hi, verdict FROM tests WHERE endpoint IN ('P1','P2','P3','P4') ORDER BY endpoint, segment")
        models[prof] = {r[0]: r[1] for r in db.all("SELECT r.variant, AVG(m.value) FROM metrics m JOIN runs r ON r.id = m.run_id WHERE m.split='test' AND m.segment='all' AND m.metric='ndcg@10' "
                                                     "AND r.kind='final' GROUP BY r.variant")}
        db.close()
    out_lines = ["# Cross-data-set synthesis (thesis 7.21)", ""]
    for ep in ("P1", "P2", "P3", "P4"):
        out_lines += [f"## {ep}", "", "| Data set | Segment | Model vs baseline | Estimate [95% interval] | Verdict |", "| :-- | :-- | :-- | :-- | :-- |"]
        for prof, tests in endpoints.items():
            out_lines += [f"| {prof} | {t['segment']} | {t['model']} vs {t['baseline']} | {t['estimate']:+.4f} [{t['ci_lo']:+.4f}, {t['ci_hi']:+.4f}] | {t['verdict']} |" for t in tests if t["endpoint"] == ep]
        out_lines.append("")
    held_out = list(endpoints)[1:]
    verdict = lambda prof, ep: [t["verdict"] for t in endpoints[prof] if t["endpoint"] == ep]
    h9 = [("superior" in verdict(p, "P1")) and verdict(p, "P3") and all(v == "non-inferior" for v in verdict(p, "P3")) for p in held_out]
    out_lines += ["## H9  the locked configuration keeps its advantage on data sets it was not tuned on", "",
                  ("inconclusive: needs at least two profiles" if not held_out else f"{'supported' if all(h9) else 'not supported'}: P1 superior and P3 non-inferior on "
                   + ", ".join(f"{p} ({'yes' if h else 'no'})" for p, h in zip(held_out, h9))), ""]
    common = sorted(set.intersection(*[set(m) for m in models.values()])) if len(models) > 1 else []
    if len(common) > 2:
        out_lines += ["## H22  Kendall tau of the accuracy rankings between data sets (overall NDCG@10, mean over seeds)", "", "| | " + " | ".join(models) + " |", "| :-- | " + " | ".join(":--" for _ in models) + " |"]
        for a in models:
            out_lines.append(f"| {a} | " + " | ".join(f"{kendall_tau([models[a][v] for v in common], [models[b][v] for v in common]):.2f}" for b in models) + " |")
        ranks = np.mean([np.argsort(np.argsort([-models[p][v] for v in common])) + 1 for p in models], 0)
        out_lines += ["", "Mean rank over data sets: " + ", ".join(f"{v} {r:.1f}" for v, r in sorted(zip(common, ranks), key=lambda x: x[1])[:10]) + " ..."]
    text = "\n".join(rows + [""] + out_lines)
    if out:
        open(out, "w", encoding="utf-8").write(text)
    return text
