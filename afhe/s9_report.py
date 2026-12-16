"""STAGE 9  REPORT  (browser)
Everything shown comes from the database: python -m afhe report           serves it on localhost (refresh the page after new runs)
                                          python -m afhe report --export report.html       one self-contained file, no server
                                          python -m afhe report --markdown thesis_tables.md  the tables as Markdown for the thesis
Self-contained (inline CSS and SVG, no network, no JavaScript)."""
import html
import json
import os
import re
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
import numpy as np
from .db import STAGE_ORDER, Db, db_path
from .config import flat

SEG = ("head", "mid", "tail", "few", "cold")
BASELINES = ("popularity", "gru4rec", "sasrec", "sasrec_text", "lightgcn", "content_only", "concat_fusion")
NAV = (("summary", "Summary"), ("pipeline", "Pipeline"), ("data", "Data"), ("results", "Results"), ("evidence", "Evidence"), ("ablations", "Ablations"),
       ("gate", "Gate"), ("training", "Training"), ("efficiency", "Efficiency"), ("models", "Models"), ("logs", "Logs"), ("config", "Configuration"))
CSS = """
:root{--ground:#F4F6F8;--ink:#17212B;--slate:#5C6B7A;--line:#D5DCE3;--pos:#1F6FB5;--neg:#C4571A;--head:"Bahnschrift","DIN Alternate","Avenir Next","Segoe UI",system-ui,sans-serif;--body:"Segoe UI",system-ui,-apple-system,sans-serif}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:1rem}
body{margin:0;background:var(--ground);color:var(--ink);font:16px/1.55 var(--body);display:grid;grid-template-columns:15rem minmax(0,1fr)}
.rail{position:sticky;top:0;align-self:start;height:100vh;overflow:auto;padding:1.5rem 1rem;border-right:1px solid var(--line)}
.rail b{display:block;font:600 1.1rem var(--head);margin-bottom:.2rem}.rail small{display:block;color:var(--slate);margin-bottom:1.2rem}
.rail a{display:block;color:var(--ink);text-decoration:none;padding:.2rem 0}.rail a:hover,.rail a:focus-visible{text-decoration:underline}
.rail .stages{margin-top:1.2rem;padding-top:.8rem;border-top:1px solid var(--line);font-size:.85rem;color:var(--slate)}
.rail .stages div{display:flex;justify-content:space-between}
main{padding:2rem clamp(1rem,4vw,3rem) 4rem;max-width:72rem}
h1{font:600 2.1rem/1.15 var(--head);margin:0 0 .3rem}h2{font:600 1.4rem var(--head);margin:3rem 0 .8rem;padding-top:.8rem;border-top:1px solid var(--ink)}
h3{font:600 1rem var(--head);margin:1.6rem 0 .4rem}p{margin:.4rem 0 .8rem;max-width:70ch}.sub{color:var(--slate)}
table{border-collapse:collapse;width:100%;font-size:.9rem;font-variant-numeric:tabular-nums;margin:.4rem 0 1rem}
th,td{padding:.3rem .6rem;border-bottom:1px solid var(--line);text-align:right;vertical-align:baseline}th{font-weight:600;border-bottom:1px solid var(--ink);white-space:nowrap}
th:first-child,td:first-child{text-align:left}table.text td,table.text th{text-align:left}tr.group td{font:600 .85rem var(--head);color:var(--slate);padding-top:.9rem;border-bottom-color:var(--ink)}
td.bar{background:linear-gradient(90deg,rgba(31,111,181,.16) var(--w),transparent var(--w))}td small{display:block;color:var(--slate);font-size:.75rem;line-height:1.2}
.wrap{overflow-x:auto}.pos{color:var(--pos);font-weight:600}.neg{color:var(--neg);font-weight:600}.mute{color:var(--slate);font-style:italic}.pos,.neg,.mute{white-space:nowrap}
svg{display:block;max-width:100%;height:auto}svg.line{max-width:640px}svg text{font:12px var(--body);fill:var(--ink)}svg .m{fill:var(--slate)}
pre{background:#fff;border:1px solid var(--line);padding:.8rem;overflow:auto;font-size:.8rem;line-height:1.4;max-height:26rem}
details{margin:.4rem 0}summary{cursor:pointer;color:var(--slate)}.legend span{margin-right:1.2rem;white-space:nowrap}
.legend i{display:inline-block;width:.8rem;height:.8rem;margin-right:.3rem;vertical-align:-.1rem}
@media(max-width:60rem){body{display:block}.rail{position:static;height:auto;border:0;border-bottom:1px solid var(--line)}.rail a{display:inline-block;margin-right:.9rem}}
@media print{body{display:block;background:#fff}.rail{display:none}h2{break-after:avoid}table,svg{break-inside:avoid}}
"""
esc = html.escape


def f4(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.4f}"


def pct(x, signed=True):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x:+.1%}" if signed else f"{x:.1%}")


def verdict(v):
    if not v:
        return ""
    good = v in ("superior", "non-inferior", "supported", "better", "negative correlation", "met")
    bad = v in ("not supported", "worse", "not met")
    return f'<span class="{"pos" if good else "neg" if bad else "mute"}">{esc(v)}</span>'


class Report:
    def __init__(self, db):
        self.db, self.tables = db, []
        r = db.stage_get("protocol"), db.stage_get("embed")
        self.data_id = None
        if all(r):
            import hashlib
            self.data_id = hashlib.sha1((r[0]["input_hash"] + r[1]["input_hash"]).encode()).hexdigest()[:8]
        self.cfg = json.loads(db.scalar("SELECT json FROM config ORDER BY id DESC LIMIT 1") or "{}")

    # ------------------------------------------------------------------ helpers
    def q(self, sql, args=()):
        return [dict(r) for r in self.db.all(sql, args)]

    def table(self, title, headers, rows, text=False):
        """rows: lists of cells (str | {"t","sub","bar"}) or ("group", label)."""
        self.tables.append((title, headers, rows))
        body = ""
        for r in rows:
            if isinstance(r, tuple) and r[0] == "group":
                body += f'<tr class="group"><td colspan="{len(headers)}">{esc(r[1])}</td></tr>'
                continue
            body += "<tr>" + "".join(self._cell(c) for c in r) + "</tr>"
        return f'<div class="wrap"><table{" class=text" if text else ""}><thead><tr>{"".join(f"<th>{esc(h)}</th>" for h in headers)}</tr></thead><tbody>{body}</tbody></table></div>'

    @staticmethod
    def _cell(c):
        if isinstance(c, dict):
            bar = f' class="bar" style="--w:{max(0, min(1, c["bar"])) * 100:.0f}%"' if c.get("bar") is not None else ""
            return f"<td{bar}>{esc(c['t'])}{'<small>' + esc(c['sub']) + '</small>' if c.get('sub') else ''}</td>"
        return f"<td>{c}</td>" if isinstance(c, str) and c.startswith("<span") else f"<td>{esc(html.unescape(str(c)))}</td>"

    def variants(self, present):
        order = list(self.cfg.get("train", {}).get("variants", []))
        return [v for v in order if v in present] + sorted(v for v in present if v not in order)

    def agg(self, sql_extra=""):
        """{(variant, segment, metric): (mean, std, n_seeds)} over final runs of the current data."""
        rows = self.q("SELECT r.variant, m.segment, m.metric, m.value FROM metrics m JOIN runs r ON r.id = m.run_id WHERE r.kind='final' AND r.data_id=? AND m.split='test'", (self.data_id,))
        d = {}
        for r in rows:
            d.setdefault((r["variant"], r["segment"], r["metric"]), []).append(r["value"])
        return {k: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v)) for k, v in d.items()}

    # ------------------------------------------------------------------ charts (inline SVG)
    def forest(self, rows, delta):
        """rows: (label, sub, estimate, lo, hi, verdict, p_text, is_noninferiority), all relative to the baseline."""
        W, L, P, H, R = 1000, 300, 330, 46, 350
        xs = [v for r in rows for v in r[2:5]] + [0, -delta]
        lo, hi = min(xs), max(xs)
        pad = (hi - lo) * .08 or .01
        sx = lambda v: L + (v - lo + pad) / (hi - lo + 2 * pad) * P
        out = [f'<svg viewBox="0 0 {W} {H * len(rows) + 30}" role="img" aria-label="Effect sizes with confidence intervals">']
        out.append(f'<line x1="{sx(0):.1f}" x2="{sx(0):.1f}" y1="2" y2="{H * len(rows)}" stroke="#17212B"/>')
        for i, (label, sub, est, a, b, vt, ptxt, ni) in enumerate(rows):
            y = H * i + H / 2 + 2
            col = "#1F6FB5" if a > 0 else "#C4571A" if b < 0 else "#5C6B7A"
            if ni:
                out.append(f'<line x1="{sx(-delta):.1f}" x2="{sx(-delta):.1f}" y1="{y - 12:.1f}" y2="{y + 12:.1f}" stroke="#C4571A" stroke-dasharray="3 2"/>')
            out.append(f'<text x="0" y="{y - 2:.1f}" style="font-weight:600">{esc(label)}</text><text class="m" x="0" y="{y + 14:.1f}">{esc(sub)}</text>'
                       f'<line x1="{sx(a):.1f}" x2="{sx(b):.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="{col}" stroke-width="2.5"/><circle cx="{sx(est):.1f}" cy="{y:.1f}" r="4.5" fill="{col}"/>'
                       f'<text x="{L + P + 24}" y="{y - 2:.1f}" style="fill:{col};font-weight:600">{est:+.1%}  {esc(vt)}</text>'
                       f'<text class="m" x="{L + P + 24}" y="{y + 14:.1f}">95% [{a:+.1%}, {b:+.1%}]  {esc(ptxt)}</text>')
        ya = H * len(rows) + 20
        out.append(f'<text class="m" x="{sx(0):.1f}" y="{ya}" text-anchor="middle">0</text>')
        for v in (lo, hi):
            if abs(sx(v) - sx(0)) > 44:
                out.append(f'<text class="m" x="{sx(v):.1f}" y="{ya}" text-anchor="middle">{v:+.0%}</text>')
        return "".join(out) + "</svg>"

    @staticmethod
    def stacked(rows):
        """rows: (label, [g_L, g_M, g_G]) -> horizontal stacked bars."""
        cols, W, L, H = ("#1F6FB5", "#C4571A", "#5C6B7A"), 560, 130, 26
        out = [f'<svg viewBox="0 0 {W + 150} {H * len(rows) + 6}" role="img" aria-label="Gate weights">']
        for i, (label, g) in enumerate(rows):
            x, y = L, 3 + H * i
            out.append(f'<text x="0" y="{y + 16}">{esc(label)}</text>')
            for v, c in zip(g, cols):
                w = (v or 0) * (W - L)
                out.append(f'<rect x="{x:.1f}" y="{y + 3}" width="{w:.1f}" height="{H - 8}" fill="{c}"/>')
                x += w
            out.append(f'<text class="m" x="{W + 8}" y="{y + 16}">{" ".join(f"{(v or 0):.2f}" for v in g)}</text>')
        return "".join(out) + "</svg>"

    @staticmethod
    def lines(series, xlabel, ylabel, W=620, H=230):
        """series: {name: [(x, y)]} -> line chart with end labels."""
        pts = [p for s in series.values() for p in s]
        if not pts:
            return ""
        x0, x1, y0, y1 = min(p[0] for p in pts), max(p[0] for p in pts), min(p[1] for p in pts), max(p[1] for p in pts)
        x1, y1 = x1 if x1 > x0 else x0 + 1, y1 if y1 > y0 else y0 + 1e-6
        sx, sy = lambda v: 48 + (v - x0) / (x1 - x0) * (W - 190), lambda v: H - 34 - (v - y0) / (y1 - y0) * (H - 54)
        cols = ["#1F6FB5", "#C4571A", "#5C6B7A", "#2A9D8F", "#8A5FBF", "#B08900", "#17212B"]
        out = [f'<svg class="line" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(ylabel)} by {esc(xlabel)}"><line x1="48" x2="{W - 142}" y1="{H - 34}" y2="{H - 34}" stroke="#D5DCE3"/><line x1="48" x2="48" y1="10" y2="{H - 34}" stroke="#D5DCE3"/>']
        out.append(f'<text class="m" x="48" y="{H - 14}">{x0:g}</text><text class="m" x="{W - 142}" y="{H - 14}" text-anchor="end">{x1:g} {esc(xlabel)}</text>'
                   f'<text class="m" x="44" y="{H - 34}" text-anchor="end">{y0:.3f}</text><text class="m" x="44" y="16" text-anchor="end">{y1:.3f}</text>')
        for i, (name, s) in enumerate(series.items()):
            c = cols[i % len(cols)]
            out.append(f'<polyline fill="none" stroke="{c}" stroke-width="2" points="{" ".join(f"{sx(a):.1f},{sy(b):.1f}" for a, b in s)}"/>'
                       f'<text x="{sx(s[-1][0]) + 6:.1f}" y="{sy(s[-1][1]) + 4:.1f}" style="fill:{c}">{esc(name)}</text>')
        return "".join(out) + "</svg>"

    # ------------------------------------------------------------------ sections
    def summary(self):
        tests = self.q("SELECT * FROM tests WHERE data_id=? ORDER BY id", (self.data_id,))
        hyps = self.q("SELECT * FROM hypotheses WHERE data_id=? ORDER BY id", (self.data_id,))
        s = self.db.stage_info("stats")
        delta = s.get("delta_rel", 0.01)
        out = ["<h1>AFHE-Rec results</h1>"]
        n_runs = self.db.scalar("SELECT COUNT(*) FROM runs WHERE kind='final' AND status='done' AND data_id=?", (self.data_id,)) or 0
        out.append(f'<p class="sub">Profile {esc(self.cfg.get("profile", "?"))}, data {esc(str(self.data_id))}, {n_runs} final runs. Full ranking over all items, history excluded, no sampled evaluation.</p>')
        if not tests:
            return "".join(out) + "<p>No statistics yet. Run <code>python -m afhe eval</code>, <code>analyze</code> and <code>stats</code>.</p>"
        rows = []
        for t in tests:
            if t["endpoint"] in ("P1", "P2", "P3", "ACC1", "ACC2", "ACC3"):
                d = json.loads(t["detail"] or "{}")
                if t["endpoint"] == "P3":
                    est, lo, hi = t["estimate"], t["ci_lo"], t["ci_hi"]
                elif d.get("relative_gain") is not None and t["estimate"]:
                    base = t["estimate"] / d["relative_gain"]
                    est, lo, hi = d["relative_gain"], t["ci_lo"] / base, t["ci_hi"] / base
                else:
                    continue
                what = {"P1": "Sparse NDCG@10", "P2": "Cold NDCG@10", "P3": "Overall NDCG@10, non-inferiority", "ACC1": "Overall NDCG@10", "ACC2": "Overall NDCG@10", "ACC3": "Overall Recall@10"}[t["endpoint"]]
                rows.append((f'{t["endpoint"]}  {what}', f'{t["model"]} vs {t["baseline"]}', est, lo, hi, t["verdict"], f'p Holm {f4(t["p_holm"])}', t["endpoint"] == "P3"))
        rows.sort(key=lambda r: r[0])
        if rows:
            out.append("<h3>Primary and accuracy endpoints, relative to the best baseline</h3>")
            out.append(self.forest(rows, delta))
            out.append(f'<p class="sub">Dots are estimates, bars 95% intervals (for P3 the left end is the one-sided lower bound used for the decision; the dashed mark is the non-inferiority margin of {delta:.1%}). '
                       "Blue means better, orange worse, grey inconclusive. p is Holm-adjusted within its family.</p>")
        if hyps:
            out.append("<h3>Hypotheses</h3>")
            out.append(self.table("Hypotheses", ["", "Statement", "Verdict", "Evidence"], [[h["id"], esc(h["statement"]), verdict(h["verdict"].split(" (")[0]), esc(h["evidence"] or "")] for h in hyps], text=True))
        return "".join(out)

    def pipeline(self):
        rows = []
        for s in STAGE_ORDER:
            r = self.db.stage_get(s)
            state = '<span class="mute">pending</span>' if not r else ('<span class="pos">done</span>' if r["status"] == "done" else f'<span class="neg">{esc(r["status"])}</span>')
            rows.append([s, state, r["finished"] if r else "", f'{int(r["seconds"])} s' if r else ""])
        out = ["<h2 id=pipeline>Pipeline</h2>", self.table("Pipeline", ["Stage", "Status", "Finished", "Duration"], rows)]
        c = self.checklist()
        out.append("<h3>Checklist (computed from the database)</h3>")
        out.append(self.table("Checklist", ["Check", "State", "Detail"], [[esc(a), verdict(b), esc(d)] for a, b, d in c], text=True))
        return "".join(out)

    def checklist(self):
        db, cfg, c = self.db, self.cfg, []
        done = lambda s: bool(db.stage_get(s) and db.stage_get(s)["status"] == "done")
        pinfo = db.stage_info("protocol")
        c.append(("Leakage checks passed (no cold item in training; test-cold never a validation target)", "met" if done("protocol") else "not met", "checked every time the protocol is built"))
        c.append(("Segment thresholds recorded", "met" if pinfo.get("thresholds") else "not met", str(pinfo.get("thresholds", ""))))
        tf = db.stage_info("data").get("text", {}).get("fields", [])
        c.append(("Item text uses only title, brand, categories, description", "met" if tf and set(tf) <= {"title", "brand", "categories", "description"} else "not met", ", ".join(tf)))
        c.append(("Evaluation is full ranking over all items", "met" if done("eval") else "not met", f'{db.stage_info("eval").get("test_users", "")} test users'))
        t = self.q("SELECT variant, COUNT(*) n FROM runs WHERE kind='tune' AND data_id=? GROUP BY variant", (self.data_id,))
        c.append(("Equal tuning budget for every tuned model", "met" if t and len({x["n"] for x in t}) == 1 else "not met", ", ".join(f'{x["variant"]}:{x["n"]}' for x in t[:6])))
        k = self.q("SELECT variant, COUNT(*) n FROM runs WHERE kind='final' AND data_id=? AND variant!='popularity' GROUP BY variant", (self.data_id,))
        c.append(("Same number of seeds for every model", "met" if k and len({x["n"] for x in k}) == 1 else "not met", f'{k[0]["n"]} seeds' if k else ""))
        si = db.stage_info("stats")
        c.append(("Best baseline chosen on validation", "met" if si.get("best_baseline") else "not met", str(si.get("best_baseline", ""))))
        cv = si.get("seed_cv_pct", {})
        c.append(("Non-inferiority margin larger than seed noise", "met" if si and (not cv or max(cv.values()) <= 100 * si.get("delta_rel", .01)) else "not met",
                  f'margin {si.get("delta_rel", "")}, largest seed variation {max(cv.values()) if cv else "n/a"}%'))
        h = self.q("SELECT COUNT(*) n FROM tests WHERE p_holm IS NOT NULL AND data_id=?", (self.data_id,))[0]["n"]
        c.append(("Holm correction applied to the primary endpoints", "met" if h >= 3 else "not met", f"{h} adjusted p-values"))
        return c

    def data_section(self):
        d, p, e = self.db.stage_info("data"), self.db.stage_info("protocol"), self.db.stage_info("embed")
        out = ["<h2 id=data>Data</h2>"]
        if not d:
            return "".join(out) + "<p>Run <code>python -m afhe prepare</code>.</p>"
        f = d["final"]
        out.append(f'<p>{f["users"]:,} users, {f["items"]:,} items, {f["interactions"]:,} interactions ({f["avg_per_user"]} per user, {f["avg_per_item"]} per item, density {f["density_pct"]}%). '
                   f'Raw sample before the k-core: {d["sampled"]["users"]:,} users, {d["sampled"]["interactions"]:,} interactions; after the k-core {d["after_kcore"]["users"]:,} users.</p>')
        if p:
            rows = [[s, f'{v["items"]:,}', f'{v["item_pct"]}%', f'{v["test_targets"]:,}', f'{v["test_pct"]}%', f'{v["val_targets"]:,}'] for s, v in p["segments"].items()]
            rows.append(["sparse (tail, few, cold)", "", "", f'{p["sparse_test_targets"]:,}', f'{p["sparse_test_pct"]}%', ""])
            out.append(self.table("Segments", ["Segment", "Items", "Share of items", "Test targets", "Share of targets", "Validation targets"], rows))
            out.append(f'<p class="sub">Held-out items: {p["test_cold_items"]} test-cold, {p["val_cold_items"]} validation-cold, {p["natural_cold_items"]} without training interactions for other reasons. '
                       f'Thresholds: {esc(str(p["thresholds"]))}.</p>')
        cov = d["text"]["coverage_pct"]
        out.append(f'<p>Item text from {", ".join(d["text"]["fields"])} (mean {d["text"]["chars_mean"]} characters). Coverage: ' + ", ".join(f"{k} {v}%" for k, v in cov.items()) + ".</p>")
        if e:
            out.append(f'<p>Text encoder {esc(e["model"])}, dimension {e["dim"]}, mean {e["tokens_mean"]} tokens, {e["truncated_pct"]}% truncated.</p>')
        return "".join(out)

    def results(self):
        A = self.agg()
        out = ["<h2 id=results>Results</h2>"]
        if not A:
            return "".join(out) + "<p>No evaluated runs yet. Run <code>python -m afhe eval</code>.</p>"
        vs = self.variants({k[0] for k in A})
        def grouped(make):
            rows, last = [], None
            for v in vs:
                g = "Baselines" if v in BASELINES else "Accuracy model" if v.startswith(("afhe_acc", "acc_")) else "AFHE-Rec and ablations"
                if g != last:
                    rows.append(("group", g))
                    last = g
                rows.append(make(v))
            return rows
        segs = ("all", "warm", *SEG, "sparse")
        mx = {s: max((A.get((v, s, "ndcg@10"), (0,))[0] for v in vs), default=1) or 1 for s in segs}
        cell = lambda v, s, m, scale=None: ({"t": f4(A[(v, s, m)][0]), "sub": f"±{A[(v, s, m)][1]:.4f}" if A[(v, s, m)][2] > 1 else "", "bar": A[(v, s, m)][0] / scale if scale else None} if (v, s, m) in A else "")
        out.append("<h3>NDCG@10 by target segment</h3><p class=sub>Mean over seeds (± standard deviation). Bars compare models within a column. Sparse is tail, few and cold together.</p>")
        out.append(self.table("NDCG@10 by segment", ["Model", *segs], grouped(lambda v: [v, *[cell(v, s, "ndcg@10", mx[s]) for s in segs]])))
        ks = sorted({int(m.split("@")[1]) for (_, _, m) in A if "@" in m and m.startswith("recall")})
        other = [f"{n}@{k}" for k in ks for n in ("recall", "precision")] + [f"ndcg@{k}" for k in ks[1:]] + ["mrr"]
        out.append("<h3>Other accuracy metrics, all targets</h3>")
        out.append(self.table("Other accuracy metrics", ["Model", *other], grouped(lambda v: [v, *[cell(v, "all", m) for m in other]])))
        k0 = ks[0] if ks else 10
        ex = [f"arp@{k0}", f"coverage@{k0}", f"gini@{k0}"]
        out.append(f"<h3>Exposure of the top-{k0} lists</h3><p class=sub>ARP is the average training popularity of recommended items, coverage the share of items ever recommended, Gini the inequality of exposure. Shares add up to 1 across segments.</p>")
        out.append(self.table("Exposure", ["Model", "ARP", "Coverage", "Gini", *[f"share {s}" for s in SEG]],
                              grouped(lambda v: [v, *[cell(v, "all", m) for m in ex], *[cell(v, s, f"share@{k0}") for s in SEG]])))
        return "".join(out)

    def evidence(self):
        tests = self.q("SELECT * FROM tests WHERE data_id=? AND family!='exploratory' ORDER BY id", (self.data_id,))
        out = ["<h2 id=evidence>Evidence</h2>"]
        if not tests:
            return "".join(out) + "<p>Run <code>python -m afhe stats</code>.</p>"
        s = self.db.stage_info("stats")
        out.append(f'<p>Paired bootstrap over test users ({s.get("bootstrap", "")} resamples), per-user metrics averaged over seeds. Best baseline by validation: <b>{esc(str(s.get("best_baseline")))}</b>. Margin δ = {s.get("delta_rel")}.</p>')
        rows = [[t["endpoint"], esc(t["model"]), esc(t["baseline"] or ""), esc(f'{t["metric"]} / {t["segment"]}'), f'{t["n"]:,}', f4(t["estimate"]), f'[{f4(t["ci_lo"])}, {f4(t["ci_hi"])}]',
                 f4(t["p"]) if t["p"] is not None else "", f4(t["p_holm"]) if t["p_holm"] is not None else "", verdict(t["verdict"])] for t in tests]
        out.append(self.table("Endpoints", ["Endpoint", "Model", "Baseline", "Metric / segment", "n", "Estimate", "95% interval", "p", "p Holm", "Verdict"], rows, text=True))
        ex = self.q("SELECT * FROM tests WHERE data_id=? AND family='exploratory' AND endpoint LIKE 'E:%' ORDER BY id", (self.data_id,))
        if ex:
            out.append("<h3>Exploratory comparisons of the accuracy model (not corrected)</h3>")
            out.append(self.table("Exploratory", ["Comparison", "Baseline", "Estimate", "95% interval", "Verdict"],
                                  [[esc(t["endpoint"][2:]), esc(t["baseline"]), f4(t["estimate"]), f'[{f4(t["ci_lo"])}, {f4(t["ci_hi"])}]', verdict(t["verdict"])] for t in ex], text=True))
        return "".join(out)

    def ablations(self):
        out = ["<h2 id=ablations>Ablations</h2>"]
        rows = self.q("SELECT * FROM tests WHERE data_id=? AND endpoint LIKE 'A:%' ORDER BY id", (self.data_id,))
        if not rows:
            return "".join(out) + "<p>No ablation comparisons yet.</p>"
        by = {}
        for t in rows:
            by.setdefault((t["endpoint"][2:], t["baseline"]), {})[t["segment"]] = t
        out.append("<p class=sub>Difference in NDCG@10 of each variant against its reference (afhe for the thesis model, afhe_acc for the accuracy model), with 95% intervals. Negative means the removed component helped.</p>")
        tr = []
        for (v, base), seg in by.items():
            row = [esc(v), esc(base)]
            for s in ("all", "sparse"):
                t = seg.get(s)
                row += [f'{f4(t["estimate"])} [{f4(t["ci_lo"])}, {f4(t["ci_hi"])}] ' + verdict(t["verdict"]) if t else ""]
            tr.append(row)
        return "".join(out) + self.table("Ablations", ["Variant", "Reference", "All targets", "Sparse targets"], tr, text=True)

    def gate(self):
        out = ["<h2 id=gate>Gate</h2>"]
        rows = self.q("SELECT r.variant, g.grp, g.key, AVG(g.g_l) l, AVG(g.g_m) m, AVG(g.g_g) g, AVG(g.var_l) vl, AVG(g.entropy) h, MIN(g.rowid) o FROM gate g JOIN runs r ON r.id = g.run_id "
                      "WHERE r.data_id=? GROUP BY r.variant, g.grp, g.key ORDER BY o", (self.data_id,))
        if not rows:
            return "".join(out) + "<p>Run <code>python -m afhe analyze</code>.</p>"
        out.append('<p class="legend"><span><i style="background:#1F6FB5"></i>semantic (L)</span><span><i style="background:#C4571A"></i>sequential (M)</span><span><i style="background:#5C6B7A"></i>collaborative (G)</span></p>')
        for v in dict.fromkeys(r["variant"] for r in rows):
            mine = [r for r in rows if r["variant"] == v]
            seg = {r["key"]: r for r in mine if r["grp"] == "segment"}
            out.append(f"<h3>{esc(v)}: mean gate weights by target segment</h3>")
            out.append(self.stacked([(k, [r["l"], r["m"], r["g"]]) for k, r in seg.items()]))
            ent = [r["h"] for r in mine if r["grp"] == "overall"]
            eff = next((r for r in mine if r["grp"] == "effect"), None)
            out.append(f'<p class="sub">Normalised entropy {f4(ent[0]) if ent else "n/a"} (1 means weights spread evenly, 0 means one evidence only).' +
                       (f' Cohen d of the weights, Cold versus Head: L {f4(eff["l"])}, M {f4(eff["m"])}, G {f4(eff["g"])}.' if eff else "") + "</p>")
            bins = [r for r in mine if r["grp"] == "count_bin"]
            if len(bins) > 1:
                out.append("<p>Weights by training popularity (log(1+n), low to high)</p>")
                out.append(self.lines({"L": [(i, r["l"]) for i, r in enumerate(bins) if r["l"] is not None], "M": [(i, r["m"]) for i, r in enumerate(bins) if r["m"] is not None],
                                       "G": [(i, r["g"]) for i, r in enumerate(bins) if r["g"] is not None]}, "popularity bin", "mean gate weight"))
        return "".join(out)

    def training(self):
        out = ["<h2 id=training>Training</h2>"]
        hp = self.q("SELECT variant, hp, objective, trials FROM best_hp WHERE data_id=? ORDER BY rowid", (self.data_id,))
        if hp:
            out.append("<h3>Tuned hyper-parameters (same random-search budget per model, validation only)</h3>")
            out.append(self.table("Tuned hyper-parameters", ["Model", "Trials", "Objective", "Chosen values"], [[esc(h["variant"]), h["trials"], f4(h["objective"]), esc(h["hp"] if h["hp"] != "{}" else "defaults")] for h in hp], text=True))
        runs = self.q("SELECT variant, COUNT(*) n, AVG(val_warm) w, AVG(val_cold) c, AVG(best_epoch) e, AVG(seconds) s, AVG(n_params) p FROM runs WHERE kind='final' AND data_id=? GROUP BY variant ORDER BY MIN(id)", (self.data_id,))
        if runs:
            out.append("<h3>Final runs (mean over seeds)</h3>")
            out.append(self.table("Final runs", ["Model", "Seeds", "Validation NDCG@10 warm", "cold", "Best epoch", "Time per run", "Parameters"],
                                  [[esc(r["variant"]), r["n"], f4(r["w"]), f4(r["c"]), f'{r["e"]:.1f}', f'{r["s"] / 60:.1f} min', f'{int(r["p"]):,}'] for r in runs]))
            key = [v for v in ("sasrec", "sasrec_text", "lightgcn", "concat_fusion", "afhe", "afhe_acc") if v in {r["variant"] for r in runs}]
            series = {}
            for v in key:
                rid = self.db.scalar("SELECT id FROM runs WHERE kind='final' AND data_id=? AND variant=? ORDER BY seed LIMIT 1", (self.data_id, v))
                pts = [(e["epoch"], e["val_warm"]) for e in self.q("SELECT epoch, val_warm FROM epochs WHERE run_id=? ORDER BY epoch", (rid,))]
                if len(pts) > 1:
                    series[v] = pts
            if series:
                out.append("<h3>Validation NDCG@10 (warm targets) per epoch, first seed</h3>" + self.lines(series, "epoch", "NDCG@10"))
        return "".join(out)

    def efficiency(self):
        rows = self.q("SELECT * FROM efficiency ORDER BY rowid")
        out = ["<h2 id=efficiency>Efficiency</h2>"]
        if not rows:
            return "".join(out) + "<p>Run <code>python -m afhe analyze</code>.</p>"
        out.append(self.table("Efficiency", ["Model", "Parameters", "Training s per epoch", "ms per 1,000 pairs", "ms per user, full ranking", "GPU MB", "Device"],
                              [[esc(r["variant"]), f'{r["n_params"]:,}', f4(r["train_sec_epoch"]) if r["train_sec_epoch"] else "", f'{r["ms_per_1000_pairs"]:.2f}', f'{r["ms_per_user_full"]:.2f}',
                                f'{r["gpu_mb"]:.0f}' if r["gpu_mb"] else "", esc(r["device"])] for r in rows]))
        return "".join(out)

    def models(self):
        rows = self.q("SELECT r.variant, COUNT(*) n, SUM(m.bytes) b FROM models m JOIN runs r ON r.id = m.run_id WHERE r.kind='final' GROUP BY r.variant ORDER BY MIN(r.id)")
        size = os.path.getsize(self.db.path) / 1e6
        out = [f"<h2 id=models>Models</h2><p>Trained weights are stored in the database ({size:.1f} MB in total). Each stored model rebuilds exactly from its configuration snapshot.</p>"]
        if rows:
            out.append(self.table("Stored models", ["Model", "Stored runs", "Weights"], [[esc(r["variant"]), r["n"], f'{r["b"] / 1e6:.2f} MB'] for r in rows]))
        out.append("<details><summary>Load a model in Python</summary><pre>from afhe import config as C\nfrom afhe.db import Db, db_path\nfrom afhe.data import load_data\nfrom afhe.s5_train import restore\n\n"
                   "cfg = C.load(profile='cpu'); db = Db(db_path(cfg)); data = load_data(db, cfg)\nrun_id = db.scalar(\"SELECT id FROM runs WHERE variant='afhe_acc' AND kind='final' ORDER BY seed LIMIT 1\")\nmodel, run_cfg = restore(db, run_id, data)</pre></details>")
        return "".join(out)

    def logs(self, n=200):
        rows = self.q("SELECT ts, stage, level, msg FROM log ORDER BY id DESC LIMIT ?", (n,))[::-1]
        body = "\n".join(f'{r["ts"]}  [{r["stage"]}] {"" if r["level"] == "INFO" else r["level"] + ": "}{r["msg"]}' for r in rows)
        total = self.db.scalar("SELECT COUNT(*) FROM log")
        return f'<h2 id=logs>Logs</h2><p class="sub">Last {len(rows)} of {total} lines. Full text at <a href="/logs.txt">/logs.txt</a>.</p><pre>{esc(body)}</pre>'

    def config(self):
        c = {k: v for k, v in self.cfg.items() if k not in ("pinned",)}
        rows = [[esc(k), esc(str(v))] for k, v in flat(c).items()]
        return f'<h2 id=config>Configuration</h2><p class="sub">Snapshot of the most recent run configuration. Every run stores its own snapshot in the database.</p>{self.table("Configuration", ["Option", "Value"], rows, text=True)}'

    # ------------------------------------------------------------------ page
    def page(self):
        parts = [self.summary(), self.pipeline(), self.data_section(), self.results(), self.evidence(), self.ablations(), self.gate(), self.training(), self.efficiency(), self.models(), self.logs(), self.config()]
        parts[0] = '<section id="summary">' + parts[0] + "</section>"
        stages = "".join(f'<div><span>{s}</span><span>{(self.db.stage_get(s) or {"status": "-"})["status"]}</span></div>' for s in STAGE_ORDER)
        nav = "".join(f'<a href="#{a}">{b}</a>' for a, b in NAV)
        return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AFHE-Rec results</title><style>{CSS}</style></head>'
                f'<body><nav class="rail" aria-label="Sections"><b>AFHE-Rec</b><small>{esc(self.cfg.get("profile", ""))}</small>{nav}<div class="stages">{stages}</div></nav><main>{"".join(parts)}</main></body></html>')

    def markdown(self):
        out = []
        for title, headers, rows in self.tables:
            if title in ("Configuration",):
                continue
            out.append(f"### {title}\n\n| " + " | ".join(headers) + " |\n|" + "---|" * len(headers))
            for r in rows:
                if isinstance(r, tuple):
                    out.append(f"| **{r[1]}** |" + " |" * (len(headers) - 1))
                else:
                    out.append("| " + " | ".join(re.sub(r"<[^>]+>", "", c["t"] + (" " + c["sub"] if c.get("sub") else "") if isinstance(c, dict) else html.unescape(str(c))) for c in r) + " |")
            out.append("")
        return "\n".join(out)


def build(db):
    return Report(db).page()


def serve(cfg, host, port, open_browser):
    path = db_path(cfg)

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            db = Db(path)
            try:
                if self.path.startswith("/logs.txt"):
                    body, ctype = "\n".join(f'{r["ts"]}  [{r["stage"]}] {r["level"]}: {r["msg"]}' for r in db.all("SELECT ts, stage, level, msg FROM log ORDER BY id")).encode(), "text/plain; charset=utf-8"
                else:
                    body, ctype = build(db).encode(), "text/html; charset=utf-8"
            finally:
                db.close()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    srv = HTTPServer((host, port), H)
    url = f"http://{host}:{port}/"
    print(f"report for profile {cfg.profile}: {url}   (Ctrl+C to stop; refresh the page after new runs)")
    if open_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
