"""STAGE 9  REPORT  (browser)
Everything shown comes from the database: python -m afhe report           serves it on localhost (refresh the page after new runs)
                                          python -m afhe report --export report.html       one self-contained file, no server
                                          python -m afhe report --markdown thesis_tables.md  the tables as Markdown for the thesis
Self-contained (inline CSS and SVG, no network, no JavaScript)."""
import html
import json
import os
import re
import xml.etree.ElementTree as ET
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
import numpy as np
from .db import STAGE_ORDER, Db, db_path
from .config import flat

SEG = ("head", "mid", "tail", "few", "cold")
BASELINES = ("popularity", "knn", "prior", "gru4rec", "gru4rec_text", "sasrec", "sasrec_text", "lightgcn", "content_only", "concat_fusion", "f2_additive", "f4_concat_avail", "proto")
NAV = (("summary", "Summary"), ("pipeline", "Pipeline"), ("data", "Data"), ("results", "Results"), ("evidence", "Evidence"), ("ablations", "Ablations"), ("operating", "Operating point"),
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
td.bar{background:linear-gradient(90deg,var(--bc,rgba(31,111,181,.20)) var(--w),transparent var(--w))}td.best{font-weight:700}table.abl td:nth-child(even),table.abl th:nth-child(even){text-align:left}td small{display:block;color:var(--slate);font-size:.75rem;line-height:1.2}
.wrap{overflow-x:auto}.pos{color:var(--pos);font-weight:600}.neg{color:var(--neg);font-weight:600}.mute{color:var(--slate);font-style:italic}.pos,.neg,.mute{white-space:nowrap}
svg{display:block;max-width:100%;height:auto}svg.line{max-width:640px}svg text{font:12px var(--body);fill:var(--ink)}svg .m{fill:var(--slate)}
pre{background:#fff;border:1px solid var(--line);padding:.8rem;overflow:auto;font-size:.8rem;line-height:1.4;max-height:26rem}
details{margin:.4rem 0}summary{cursor:pointer;color:var(--slate)}.legend span{margin-right:1.2rem;white-space:nowrap}
.legend i{display:inline-block;width:.8rem;height:.8rem;margin-right:.3rem;vertical-align:-.1rem}
.sr-only{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}
@media(max-width:60rem){body{display:block}.rail{position:static;height:auto;border:0;border-bottom:1px solid var(--line)}.rail a{display:inline-block;margin-right:.9rem}}
@media print{body{display:block;background:#fff}.rail{display:none}h2{break-after:avoid}table,svg{break-inside:avoid}}
"""
esc = html.escape


def f4(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.4f}"


def pct(x, signed=True):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x:+.1%}" if signed else f"{x:.1%}")


class H(str):
    """Trusted, already escaped HTML: rendered as is inside a table cell."""


def verdict(v):
    if not v:
        return ""
    good = v in ("superior", "non-inferior", "supported", "better", "negative correlation", "met")
    bad = v in ("not supported", "worse", "not met")
    return H(f'<span class="{"pos" if good else "neg" if bad else "mute"}">{esc(v)}</span>')


def div_bg(f):
    """Diverging bar from the cell centre: blue to the right (better), orange to the left (worse); f in [-1, 1]."""
    f = max(-1.0, min(1.0, f))
    e = 50 + 50 * f
    if f >= 0:
        return f"linear-gradient(90deg,transparent 50%,rgba(31,111,181,.32) 50%,rgba(31,111,181,.32) {e:.0f}%,transparent {e:.0f}%)"
    return f"linear-gradient(90deg,transparent {e:.0f}%,rgba(196,87,26,.32) {e:.0f}%,rgba(196,87,26,.32) 50%,transparent 50%)"


def group_of(v):
    return "Baselines" if v in BASELINES else "Accuracy model" if v.startswith(("afhe_acc", "acc_", "ao")) else "AFHE-Rec and ablations"


GROUP_COLOR = {"Baselines": "#9AA7B4", "AFHE-Rec and ablations": "#1F6FB5", "Accuracy model": "#0E4C8A"}
BLUE, ORANGE, SLATE = "#1F6FB5", "#C4571A", "#5C6B7A"


def legend(items):
    return '<p class="legend">' + "".join(f'<span><i style="background:{c}"></i>{esc(t)}</span>' for t, c in items) + "</p>"


class Report:
    def __init__(self, db, compact=False, semantic_html=False):
        self.db, self.tables = db, []
        self.compact = compact
        self.semantic_html = semantic_html
        r = db.stage_get("protocol"), db.stage_get("embed")
        self.data_id = None
        if all(r):
            import hashlib
            self.data_id = hashlib.sha1((r[0]["input_hash"] + r[1]["input_hash"]).encode()).hexdigest()[:8]
        self.cfg = json.loads(db.scalar("SELECT json FROM config ORDER BY id DESC LIMIT 1") or "{}")

    # ------------------------------------------------------------------ helpers
    def q(self, sql, args=()):
        return [dict(r) for r in self.db.all(sql, args)]

    def table(self, title, headers, rows, text=False, cls=""):
        """rows: lists of cells or ("group", label). A cell is plain text, H (trusted HTML) or a dict:
        {"t": text, "sub": small second line, "bar": 0..1 bar, "tone": "s" for a neutral bar, "div": -1..1 diverging bar, "best": bold}."""
        self.tables.append((title, headers, rows))
        body = ""
        for ri, r in enumerate(rows):
            if isinstance(r, tuple) and r[0] == "group":
                group = str(r[1])
                semantic_row = (f' data-row-index="{ri}" data-row-key="{esc(group)}"'
                                f' data-row-label="{esc(group)}" data-row-type="group"') if self.semantic_html else ' data-row-type="group"'
                cell_semantic = (f' data-row-index="{ri}" data-row-label="{esc(group)}"'
                                 f' data-column-index="0" data-column-span="{len(headers)}"'
                                 f' data-column-label="all columns" data-value="{esc(group)}"') if self.semantic_html else ""
                body += (f'<tr class="group"{semantic_row}><td colspan="{len(headers)}"{cell_semantic}>'
                         f'{esc(group)}</td></tr>')
            else:
                first = r[0] if r else ""
                row_label = str(first.get("t", "") if isinstance(first, dict) else
                                html.unescape(re.sub(r"<[^>]+>", "", str(first))) if isinstance(first, H) else first)
                row_attr = (f' data-row-index="{ri}" data-row-key="{esc(str(row_label))}"'
                            f' data-row-label="{esc(str(row_label))}"') if self.semantic_html else ""
                cells = "".join(self._cell(c, headers[ci], row_label, ci, ri)
                                for ci, c in enumerate(r))
                body += f"<tr{row_attr}>" + cells + "</tr>"
        classes = " ".join(x for x in ("text" if text else "", cls) if x)
        head = "".join(
            f'<th{" scope=col" if self.semantic_html else ""}'
            f'{" data-column-index=" + chr(34) + str(i) + chr(34) + " data-column-key=" + chr(34) + esc(h) + chr(34) if self.semantic_html else ""}>'
            f'{esc(h)}</th>' for i, h in enumerate(headers))
        caption = (f'<caption class="sr-only">{esc(title)}. Each row is an observation; '
                   f'each column describes the named field.</caption>') if self.semantic_html else ""
        semantic = (f' data-report-table="{esc(title)}" data-row-count="{len(rows)}" '
                    f'data-column-count="{len(headers)}" aria-label="{esc(title)}"') if self.semantic_html else ""
        return (f'<div class="wrap"><table{(" class=" + chr(34) + classes + chr(34)) if classes else ""}'
                f'{semantic}>{caption}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')

    def _cell(self, c, column=None, row=None, column_index=None, row_index=None):
        classes, styles, meta = [], [], None
        if isinstance(c, H):
            content = str(c)
            display = html.unescape(re.sub(r"<[^>]+>", "", str(c)))
            meta = {"kind": "trusted-html", "text": display}
        elif isinstance(c, dict):
            display = str(c.get("t", ""))
            content = esc(display) + ("<small>" + esc(c["sub"]) + "</small>" if c.get("sub") else "")
            if c.get("bar") is not None:
                classes.append("bar")
                styles.append("--w:%.0f%%" % (max(0.0, min(1.0, c["bar"])) * 100))
                if c.get("tone") == "s":
                    styles.append("--bc:rgba(92,107,122,.24)")
            if c.get("div") is not None:
                styles.append("background:" + div_bg(c["div"]))
            if c.get("best"):
                classes.append("best")
            meta = {k: c[k] for k in ("t", "sub", "bar", "tone", "div", "best") if k in c}
        else:
            display = html.unescape(str(c))
            content = esc(display)
        attrs = ""
        if classes:
            attrs += ' class="' + " ".join(classes) + '"'
        if styles:
            attrs += ' style="' + ";".join(styles) + '"'
        if self.semantic_html:
            attrs += (f' data-column="{esc(str(column or ""))}" data-row="{esc(str(row or ""))}"'
                      f' data-column-label="{esc(str(column or ""))}" data-row-label="{esc(str(row or ""))}"'
                      f' data-column-index="{column_index if column_index is not None else ""}"'
                      f' data-row-index="{row_index if row_index is not None else ""}"'
                      f' data-value="{esc(display)}"')
            if meta is not None:
                attrs += (f' data-cell-value="{esc(display)}"'
                          f' data-cell-meta="{esc(json.dumps(meta, ensure_ascii=False, separators=(",", ":")))}"')
        return f"<td{attrs}>{content}</td>"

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
        W, L, P, H = 1000, 300, 330, 46
        xs = [v for r in rows for v in r[2:5]] + [0, -delta]
        lo, hi = min(xs), max(xs)
        pad = (hi - lo) * .08 or .01
        sx = lambda v: L + (v - lo + pad) / (hi - lo + 2 * pad) * P
        out = [f'<svg viewBox="0 0 {W} {H * len(rows) + 30}" role="img" aria-label="Effect sizes with confidence intervals">']
        out.append(f'<line x1="{sx(0):.1f}" x2="{sx(0):.1f}" y1="2" y2="{H * len(rows)}" stroke="#17212B"/>')
        for i, (label, sub, est, a, b, vt, ptxt, ni) in enumerate(rows):
            y = H * i + H / 2 + 2
            col = "#1F6FB5" if a > 0 else "#C4571A" if b < 0 else "#5C6B7A"
            row_key = esc(str(label))
            out.append(f'<g role="group" data-svg-row-index="{i}" data-svg-row-label="{row_key}" data-column-label="Effect size and confidence interval" aria-label="Effect for {row_key}">')
            if ni:
                out.append(f'<line x1="{sx(-delta):.1f}" x2="{sx(-delta):.1f}" y1="{y - 12:.1f}" y2="{y + 12:.1f}" stroke="#C4571A" stroke-dasharray="3 2" data-row-label="{row_key}" data-column-label="Non-inferiority margin" data-value="{(-delta):.8f}"/>')
            out.append(f'<text x="0" y="{y - 2:.1f}" style="font-weight:600" data-label-role="row" data-row-label="{row_key}">{row_key}</text><text class="m" x="0" y="{y + 14:.1f}" data-row-label="{row_key}">{esc(sub)}</text>'
                       f'<line x1="{sx(a):.1f}" x2="{sx(b):.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="{col}" stroke-width="2.5" data-row-label="{row_key}" data-column-label="95% confidence interval" data-ci-low="{a:.8f}" data-ci-high="{b:.8f}"/><circle cx="{sx(est):.1f}" cy="{y:.1f}" r="4.5" fill="{col}" data-row-label="{row_key}" data-column-label="Effect estimate" data-value="{est:.8f}"/>'
                       f'<text x="{L + P + 24}" y="{y - 2:.1f}" style="fill:{col};font-weight:600" data-row-label="{row_key}" data-column-label="Effect estimate and verdict" data-value="{est:.8f}">{est:+.1%}  {esc(vt)}</text>'
                       f'<text class="m" x="{L + P + 24}" y="{y + 14:.1f}" data-row-label="{row_key}" data-column-label="Confidence interval and p-value" data-ci-low="{a:.8f}" data-ci-high="{b:.8f}">95% [{a:+.1%}, {b:+.1%}]  {esc(ptxt)}</text>')
            out.append("</g>")
        ya = H * len(rows) + 20
        out.append(f'<text class="m" x="{sx(0):.1f}" y="{ya}" text-anchor="middle">0</text>')
        for v in (lo, hi):
            if abs(sx(v) - sx(0)) > 44:
                out.append(f'<text class="m" x="{sx(v):.1f}" y="{ya}" text-anchor="middle">{v:+.0%}</text>')
        return "".join(out) + "</svg>"

    @staticmethod
    def stacked(rows):
        """Horizontal stacked bars with explicit row, branch-column and numeric-value semantics."""
        cols = (("#1F6FB5", "semantic (L)"), ("#C4571A", "sequential (M)"), ("#5C6B7A", "collaborative (G)"))
        W, L, H = 560, 130, 26
        out = [f'<svg viewBox="0 0 {W + 150} {H * len(rows) + 6}" role="img" aria-label="Gate weights">']
        for i, (label, g) in enumerate(rows):
            x, y = L, 3 + H * i
            row_label = esc(str(label))
            out.append(f'<g role="group" data-svg-row-index="{i}" data-svg-row-label="{row_label}" aria-label="Gate segment {row_label}">')
            out.append(f'<text x="0" y="{y + 16}" data-label-role="row" data-row-label="{row_label}" data-column-label="Gate segment">{row_label}</text>')
            for j, (v, (color, column_label)) in enumerate(zip(g, cols)):
                value = float(v or 0)
                width = value * (W - L)
                out.append(f'<rect x="{x:.1f}" y="{y + 3}" width="{width:.1f}" height="{H - 8}" fill="{color}" data-svg-column-index="{j}" data-column-label="{esc(column_label)}" data-row-label="{row_label}" data-value="{value:.8f}" data-value-format="decimal"/>')
                x += width
            out.append(f'<text class="m" x="{W + 8}" y="{y + 16}" data-label-role="row-values" data-row-label="{row_label}" data-column-label="L M G values" data-value="{esc(" ".join(f"{(v or 0):.2f}" for v in g))}">{" ".join(f"{(v or 0):.2f}" for v in g)}</text>')
            out.append("</g>")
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
            points_json = esc(json.dumps([[float(a), float(b)] for a, b in s], separators=(",", ":")))
            series_name = esc(str(name))
            out.append(f'<g role="group" data-svg-row-label="{series_name}" data-column-label="{esc(ylabel)} by {esc(xlabel)}" data-series="{series_name}">'
                       f'<polyline fill="none" stroke="{c}" stroke-width="2" points="{" ".join(f"{sx(a):.1f},{sy(b):.1f}" for a, b in s)}" data-row-label="{series_name}" data-column-label="{esc(ylabel)} over {esc(xlabel)}" data-values="{points_json}" data-value="{float(s[-1][1]):.8f}"/>'
                       f'<text x="{sx(s[-1][0]) + 6:.1f}" y="{sy(s[-1][1]) + 4:.1f}" style="fill:{c}" data-row-label="{series_name}" data-column-label="Series label">{series_name}</text></g>')
        return "".join(out) + "</svg>"

    # ------------------------------------------------------------------ sections
    def leaderboard(self, vs, A, panels):
        """One row per model, one bar panel per target subset: NDCG@10 mean over seeds, whisker = std, outline = best of the panel."""
        Lw, Pw, gap, rh, top = 170, 220, 30, 22, 26
        W = Lw + len(panels) * (Pw + gap)
        out = [f'<svg viewBox="0 0 {W} {top + rh * len(vs) + 6}" role="img" aria-label="NDCG@10 per model">']
        for i, v in enumerate(vs):
            y = top + rh * i
            if i and group_of(v) != group_of(vs[i - 1]):
                out.append(f'<line x1="0" x2="{W}" y1="{y}" y2="{y}" stroke="#D5DCE3"/>')
            out.append(f'<text x="0" y="{y + 15}" data-label-role="row" data-row-label="{esc(v)}">{esc(v)}</text>')
        for pi, (seg, title) in enumerate(panels):
            vals = {v: A[(v, seg, "ndcg@10")] for v in vs if (v, seg, "ndcg@10") in A}
            if not vals:
                continue
            x0, mx, best = Lw + pi * (Pw + gap), max(m + sd for m, sd, _ in vals.values()) or 1.0, max(m for m, _, _ in vals.values())
            sc = (Pw - 70) / mx
            out.append(f'<text x="{x0}" y="14" style="font-weight:600">{esc(title)}</text>')
            for i, v in enumerate(vs):
                if v not in vals:
                    continue
                m, sd, n = vals[v]
                y, win = top + rh * i, m >= best - 1e-12
                row_key, column_key = esc(str(v)), esc(str(title))
                out.append(f'<rect x="{x0}" y="{y + 4}" width="{max(m * sc, 1):.1f}" height="{rh - 8}" fill="{GROUP_COLOR[group_of(v)]}" data-row-label="{row_key}" data-column-label="{column_key}" data-value="{m:.8f}" data-value-format="ndcg@10"' + (' stroke="#17212B" stroke-width="1.6"' if win else "") + "/>")
                if n > 1:
                    out.append(f'<line x1="{x0 + max(m - sd, 0) * sc:.1f}" x2="{x0 + (m + sd) * sc:.1f}" y1="{y + rh / 2}" y2="{y + rh / 2}" stroke="#17212B" stroke-opacity=".55" data-row-label="{row_key}" data-column-label="{column_key} standard deviation" data-ci-low="{max(m - sd, 0):.8f}" data-ci-high="{m + sd:.8f}"/>')
                out.append(f'<text class="m" x="{x0 + (m + sd) * sc + 6:.1f}" y="{y + 15}" data-row-label="{row_key}" data-column-label="{column_key}" data-value="{m:.8f}"' + (' style="font-weight:700"' if win else "") + f">{m:.4f}</text>")
        return "".join(out) + "</svg>"

    @staticmethod
    def profile(series, labels, W=620, H=230):
        """NDCG@10 of a few models across the item segments (where does each model win?)."""
        top = max(y for s in series.values() for y in s) * 1.1 or 1.0
        sx, sy = (lambda i: 48 + i / max(len(labels) - 1, 1) * (W - 190)), (lambda v: H - 34 - v / top * (H - 54))
        cols = [BLUE, ORANGE, SLATE, "#2A9D8F", "#8A5FBF", "#B08900"]
        out = [f'<svg class="line" viewBox="0 0 {W} {H}" role="img" aria-label="NDCG@10 by segment"><line x1="48" x2="{W - 142}" y1="{H - 34}" y2="{H - 34}" stroke="#D5DCE3"/>']
        out += [f'<text class="m" x="{sx(i):.1f}" y="{H - 14}" text-anchor="middle">{esc(l)}</text>' for i, l in enumerate(labels)]
        out.append(f'<text class="m" x="44" y="{H - 34}" text-anchor="end">0</text><text class="m" x="44" y="16" text-anchor="end">{top:.3f}</text>')
        for k, (name, ys) in enumerate(series.items()):
            c = cols[k % len(cols)]
            pts = [(sx(i), sy(y)) for i, y in enumerate(ys)]
            series_name = esc(str(name))
            values_json = esc(json.dumps([float(y) for y in ys], separators=(",", ":")))
            out.append(f'<g role="group" data-svg-row-label="{series_name}" data-column-label="NDCG@10 by segment" data-series="{series_name}">')
            out.append(f'<polyline fill="none" stroke="{c}" stroke-width="2" points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" data-row-label="{series_name}" data-column-label="NDCG@10 across segments" data-values="{values_json}"/>')
            out += [f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3.5" fill="{c}" data-row-label="{series_name}" data-column-label="{esc(labels[i])}" data-value="{float(ys[i]):.8f}" data-value-format="ndcg@10"/>' for i, (a, b) in enumerate(pts)]
            out.append(f'<text x="{pts[-1][0] + 8:.1f}" y="{pts[-1][1] + 4:.1f}" style="fill:{c}" data-row-label="{series_name}" data-column-label="Series label">{series_name}</text></g>')
        return "".join(out) + "</svg>"

    def ablation_forest(self, by):
        """Difference in NDCG@10 of each variant against its reference with 95% interval, for all targets and for Sparse targets."""
        Lw, Pw, gap, rh, top = 190, 250, 50, 24, 26
        items, W = list(by.items()), Lw + 2 * (Pw + gap)
        out = [f'<svg viewBox="0 0 {W} {top + rh * len(items) + 24}" role="img" aria-label="Ablation effects">']
        for i, ((v, base), seg) in enumerate(items):
            y = top + rh * i
            if i and items[i - 1][0][1] != base:
                out.append(f'<line x1="0" x2="{W}" y1="{y}" y2="{y}" stroke="#D5DCE3"/>')
            out.append(f'<text x="0" y="{y + 16}" data-label-role="row" data-row-label="{esc(v)}">{esc(v)}</text>')
        for pi, (s, title) in enumerate((("all", "All targets"), ("sparse", "Sparse targets"))):
            ts = [seg[s] for _, seg in items if s in seg]
            if not ts:
                continue
            m = max(max(abs(t["ci_lo"]), abs(t["ci_hi"]), abs(t["estimate"])) for t in ts) * 1.1 or 1e-3
            x0 = Lw + pi * (Pw + gap)
            sx = lambda v, x0=x0, m=m: x0 + (v + m) / (2 * m) * Pw
            ye = top + rh * len(items) + 14
            out.append(f'<text x="{x0}" y="14" style="font-weight:600">{title}</text><line x1="{sx(0):.1f}" x2="{sx(0):.1f}" y1="{top - 4}" y2="{ye - 12}" stroke="#17212B"/>'
                       f'<text class="m" x="{x0}" y="{ye}">{-m:+.3f}</text><text class="m" x="{sx(0):.1f}" y="{ye}" text-anchor="middle">0</text><text class="m" x="{x0 + Pw}" y="{ye}" text-anchor="end">{m:+.3f}</text>')
            for i, (_, seg) in enumerate(items):
                t = seg.get(s)
                if not t:
                    continue
                y, c = top + rh * i + rh / 2, BLUE if t["ci_lo"] > 0 else ORANGE if t["ci_hi"] < 0 else SLATE
                variant, _base = items[i][0]
                row_key, column_key = esc(str(variant)), esc(title)
                out.append(f'<line x1="{sx(t["ci_lo"]):.1f}" x2="{sx(t["ci_hi"]):.1f}" y1="{y}" y2="{y}" stroke="{c}" stroke-width="2.5" data-row-label="{row_key}" data-column-label="{column_key} 95% confidence interval" data-ci-low="{t["ci_lo"]:.8f}" data-ci-high="{t["ci_hi"]:.8f}"/><circle cx="{sx(t["estimate"]):.1f}" cy="{y}" r="4.5" fill="{c}" data-row-label="{row_key}" data-column-label="{column_key} estimate" data-value="{t["estimate"]:.8f}"/>')
        return "".join(out) + "</svg>"

    def summary(self):
        tests = self.q("SELECT * FROM tests WHERE data_id=? ORDER BY id", (self.data_id,))
        hyps = self.q("SELECT * FROM hypotheses WHERE data_id=? ORDER BY id", (self.data_id,))
        s = self.db.stage_info("stats") or {}
        delta = s.get("delta_rel", 0.03)
        out = ["<h1>AFHE-Rec results</h1>"]
        n_runs = self.db.scalar("SELECT COUNT(*) FROM runs WHERE kind='final' AND status='done' AND data_id=?", (self.data_id,)) or 0
        out.append(f'<p class="sub">Profile {esc(self.cfg.get("profile", "?"))}, data {esc(str(self.data_id))}, {n_runs} final runs. Full ranking over all items, history excluded, no sampled evaluation.</p>')
        if not tests:
            return "".join(out) + "<p>No statistics yet. Run <code>python -m afhe eval</code>, <code>analyze</code> and <code>stats</code>.</p>"
        rows = []
        for t in tests:
            if t["endpoint"] in ("P1", "P2", "P3", "P4", "ACC1", "ACC2", "ACC3"):
                d = json.loads(t["detail"] or "{}")
                if t["endpoint"] == "P3":
                    est, lo, hi = t["estimate"], t["ci_lo"], t["ci_hi"]
                elif d.get("relative_gain") is not None and t["estimate"]:
                    base = t["estimate"] / d["relative_gain"]
                    est, lo, hi = d["relative_gain"], t["ci_lo"] / base, t["ci_hi"] / base
                else:
                    continue
                what = f'{t["metric"]} / {t["segment"]}' + (", non-inferiority" if t["endpoint"] == "P3" else "")
                rows.append((f'{t["endpoint"]}  {what}', f'{t["model"]} vs {t["baseline"]}', est, lo, hi, t["verdict"], f'p Holm {f4(t["p_holm"])}' if t["p_holm"] is not None else f'p {f4(t["p"])}', t["endpoint"] == "P3"))
        rows.sort(key=lambda r: r[0])
        if rows:
            out.append("<h3>Primary and accuracy endpoints, relative to the best baseline</h3>")
            out.append(self.forest(rows, delta))
            out.append(f'<p class="sub">Dots are estimates, bars 95% intervals (for P3 the left end is the one-sided lower bound used for the decision; the dashed mark is the non-inferiority margin of {delta:.1%}). '
                       "Blue means better, orange worse, grey inconclusive. p is Holm-adjusted within its family.</p>")
        if hyps:
            out.append("<h3>Hypotheses</h3>")
            out.append(self.table("Hypotheses", ["", "Statement", "Verdict", "Evidence"], [[h["id"], h["statement"], verdict(h["verdict"].split(" (")[0]), h["evidence"] or ""] for h in hyps], text=True))
        return "".join(out)

    def pipeline(self):
        stages = [(s, self.db.stage_get(s)) for s in STAGE_ORDER]
        mx = max([r["seconds"] or 0 for _, r in stages if r] + [1])
        rows = []
        for s, r in stages:
            state = H('<span class="mute">pending</span>') if not r else H('<span class="pos">done</span>') if r["status"] == "done" else H(f'<span class="neg">{esc(r["status"])}</span>')
            rows.append([s, state, r["finished"] if r else "", {"t": f'{int(r["seconds"] or 0)} s', "bar": (r["seconds"] or 0) / mx, "tone": "s"} if r else ""])
        out = ["<h2 id=pipeline>Pipeline</h2>", self.table("Pipeline", ["Stage", "Status", "Finished", "Duration"], rows)]
        out.append("<h3>Checklist (computed from the database)</h3>")
        out.append(self.table("Checklist", ["Check", "State", "Detail"], [[a, verdict(b), d] for a, b, d in self.checklist()], text=True))
        return "".join(out)

    def checklist(self):
        db, c = self.db, []
        done = lambda s: bool(db.stage_get(s) and db.stage_get(s)["status"] == "done")
        pinfo = db.stage_info("protocol") or {}
        c.append(("Leakage checks passed (no cold item in training; test-cold never a validation target)", "met" if done("protocol") else "not met", "checked every time the protocol is built"))
        c.append(("Segment thresholds recorded", "met" if pinfo.get("thresholds") else "not met", str(pinfo.get("thresholds", ""))))
        tf = ((db.stage_info("data") or {}).get("text") or {}).get("fields", [])
        c.append(("Item text uses only title, brand, categories, description", "met" if tf and set(tf) <= {"title", "brand", "categories", "description"} else "not met", ", ".join(tf)))
        eval_info = db.stage_info("eval") or {}
        c.append(("Evaluation is full ranking over all items", "met" if done("eval") else "not met", f'{eval_info.get("test_users", "")} test users'))
        t = self.q("SELECT variant, COUNT(*) n FROM runs WHERE kind='tune' AND data_id=? GROUP BY variant", (self.data_id,))
        c.append(("Equal tuning budget for every tuned model", "met" if t and len({x["n"] for x in t}) == 1 else "not met", ", ".join(f'{x["variant"]}:{x["n"]}' for x in t[:6])))
        k = self.q("SELECT variant, COUNT(*) n FROM runs WHERE kind='final' AND data_id=? AND variant!='popularity' GROUP BY variant", (self.data_id,))
        c.append(("Same number of seeds for every model", "met" if k and len({x["n"] for x in k}) == 1 else "not met", f'{k[0]["n"]} seeds' if k else ""))
        si = db.stage_info("stats") or {}
        c.append(("Strongest baselines and operating point chosen on validation", "met" if si.get("strongest") else "not met", str(si.get("strongest", ""))))
        cv = si.get("seed_cv_pct") or {}
        c.append(("Non-inferiority margin larger than twice the seed noise", "met" if si and (not cv or 2 * max(cv.values()) <= 100 * si.get("delta_rel", .03)) else "not met",
                  f'margin {si.get("delta_rel", "")}, largest seed variation {max(cv.values()) if cv else "n/a"}%'))
        h = self.q("SELECT COUNT(*) n FROM tests WHERE p_holm IS NOT NULL AND data_id=?", (self.data_id,))[0]["n"]
        c.append(("Holm correction applied to the primary endpoints", "met" if h >= 3 else "not met", f"{h} adjusted p-values"))
        return c

    def data_section(self):
        d, p, e = (self.db.stage_info("data") or {}), (self.db.stage_info("protocol") or {}), (self.db.stage_info("embed") or {})
        out = ["<h2 id=data>Data</h2>"]
        if not d:
            return "".join(out) + "<p>Run <code>python -m afhe prepare</code>.</p>"
        f = d.get("final") or {}
        if not f:
            return "".join(out) + '<p class="sub">Data-stage counts are unavailable in this saved metadata record.</p>'
        # Older completed data stages stored only the counts. Derive the
        # descriptive statistics so reports remain readable without rerunning
        # the expensive raw-data preparation stage.
        users, items, interactions = (int(f.get(k, 0) or 0) for k in ("users", "items", "interactions"))
        avg_user = f.get("avg_per_user")
        if avg_user is None:
            avg_user = round(interactions / users, 2) if users else 0
        avg_item = f.get("avg_per_item")
        if avg_item is None:
            avg_item = round(interactions / items, 2) if items else 0
        density = f.get("density_pct")
        if density is None:
            density = round(100 * interactions / (users * items), 4) if users and items else 0
        sampled, after = d.get("sampled") or {}, d.get("after_kcore") or {}
        out.append(f'<p>{users:,} users, {items:,} items, {interactions:,} interactions ({avg_user} per user, {avg_item} per item, density {density}%). '
                   f'Raw sample before the k-core: {sampled.get("users", 0):,} users, {sampled.get("interactions", 0):,} interactions; after the k-core {after.get("users", 0):,} users.</p>')
        if p and p.get("segments"):
            sg = p.get("segments") or {}
            mi, mt = max(v["item_pct"] for v in sg.values()) or 1, max(v["test_pct"] for v in sg.values()) or 1
            rows = [[s, f'{v["items"]:,}', {"t": f'{v["item_pct"]}%', "bar": v["item_pct"] / mi, "tone": "s"}, f'{v["test_targets"]:,}', {"t": f'{v["test_pct"]}%', "bar": v["test_pct"] / mt}, f'{v["val_targets"]:,}']
                    for s, v in sg.items()]
            rows.append(["sparse (tail, few, cold)", "", "", f'{p.get("sparse_test_targets", 0):,}', {"t": f'{p.get("sparse_test_pct", 0)}%', "bar": p.get("sparse_test_pct", 0) / mt}, ""])
            out.append(self.table("Segments", ["Segment", "Items", "Share of items", "Test targets", "Share of targets", "Validation targets"], rows))
            out.append(f'<p class="sub">Held-out items: {p.get("test_cold_items", 0)} test-cold, {p.get("val_cold_items", 0)} validation-cold, {p.get("natural_cold_items", 0)} without training interactions for other reasons. '
                       f'Thresholds: {esc(str(p.get("thresholds", {})))}.</p>')
        text_info = d.get("text")
        if isinstance(text_info, dict):
            fields = text_info.get("fields") or []
            chars_mean = text_info.get("chars_mean")
            coverage = text_info.get("coverage_pct") or {}
            if fields or chars_mean is not None or coverage:
                field_label = ", ".join(str(x) for x in fields) or "unspecified fields"
                mean_label = f" (mean {chars_mean} characters)" if chars_mean is not None else ""
                coverage_label = ", ".join(f"{k} {v}%" for k, v in coverage.items())
                out.append(f'<p>Item text from {esc(field_label)}{mean_label}.' + (f' Coverage: {coverage_label}.' if coverage_label else "") + "</p>")
            else:
                out.append('<p class="sub">Item-text metadata is unavailable in this saved data-stage record.</p>')
        else:
            out.append('<p class="sub">Item-text metadata is unavailable in this saved data-stage record.</p>')
        if e:
            out.append(f'<p>Text encoder {esc(str(e.get("model", "unknown")))}, dimension {e.get("dim", "n/a")}, mean {e.get("tokens_mean", "n/a")} tokens, {e.get("truncated_pct", "n/a")}% truncated.</p>')
        return "".join(out)

    def results(self):
        A = self.agg()
        out = ["<h2 id=results>Results</h2>"]
        if not A:
            return "".join(out) + "<p>No evaluated runs yet. Run <code>python -m afhe eval</code>.</p>"
        vs, segs = self.variants({k[0] for k in A}), ("all", "warm", *SEG, "sparse")
        top = lambda s, m: max((A[(v, s, m)][0] for v in vs if (v, s, m) in A), default=0.0)

        def cell(v, s, m, tone=None):
            if (v, s, m) not in A:
                return ""
            mean, sd, n = A[(v, s, m)]
            t = top(s, m)
            return {"t": f4(mean), "sub": f"±{sd:.4f}" if n > 1 else "", "bar": mean / t if t else 0, "tone": tone, "best": tone is None and mean >= t - 1e-12}

        def grouped(make):
            rows, last = [], None
            for v in vs:
                if group_of(v) != last:
                    last = group_of(v)
                    rows.append(("group", last))
                rows.append(make(v))
            return rows
        out.append(legend(list(GROUP_COLOR.items())))
        out.append("<h3>NDCG@10 at a glance</h3><p class=sub>Bar: mean over seeds. Whisker: one standard deviation. Outline: best model of the panel.</p>")
        out.append(self.leaderboard(vs, A, (("all", "All targets"), ("sparse", "Sparse targets"), ("cold", "Cold targets"))))
        best = {}
        for s in segs:
            vals = sorted(((A[(v, s, "ndcg@10")][0], v) for v in vs if (v, s, "ndcg@10") in A), reverse=True)
            if vals:
                best[s] = (vals[0], vals[1] if len(vals) > 1 else None)
        mb = max((b[0][0] for b in best.values()), default=1.0) or 1.0
        out.append("<h3>Best model per target subset</h3>")
        out.append(self.table("Best model per target subset", ["Target subset", "Best model", "NDCG@10", "Lead over runner-up", "Runner-up"],
                              [[s, b[0][1], {"t": f4(b[0][0]), "bar": b[0][0] / mb}, {"t": pct(b[0][0] / b[1][0] - 1) if b[1] and b[1][0] else "", "bar": min(1.0, (b[0][0] / b[1][0] - 1) if b[1] and b[1][0] else 0), "tone": "s"}, b[1][1] if b[1] else ""]
                               for s, b in best.items()]))
        key = [v for v in ("sasrec", "lightgcn", "concat_fusion", "afhe", "afhe_acc") if all((v, s, "ndcg@10") in A for s in SEG)]
        if key:
            out.append("<h3>Where each model wins: NDCG@10 from popular to cold items</h3>" + self.profile({v: [A[(v, s, "ndcg@10")][0] for s in SEG] for v in key}, SEG))
        out.append("<h3>NDCG@10 by target segment</h3><p class=sub>Mean over seeds with standard deviation below. Bars compare models within a column, bold marks the best. Sparse is tail, few and cold together.</p>")
        out.append(self.table("NDCG@10 by segment", ["Model", *segs], grouped(lambda v: [v, *[cell(v, s, "ndcg@10") for s in segs]])))
        ks = sorted({int(m.split("@")[1]) for (_, _, m) in A if m.startswith("recall@")})
        other = [f"{n}@{k}" for k in ks for n in ("recall", "precision")] + [f"ndcg@{k}" for k in ks[1:]] + ["mrr"]
        out.append("<h3>Other accuracy metrics, all targets</h3>")
        out.append(self.table("Other accuracy metrics", ["Model", *other], grouped(lambda v: [v, *[cell(v, "all", m) for m in other]])))
        k0 = 10 if 10 in ks else (ks[0] if ks else 10)
        out.append(f"<h3>Exposure of the top-{k0} lists</h3><p class=sub>ARP: average training popularity of recommended items. Coverage: share of items ever recommended. Gini: inequality of exposure. Shares: part of all top-{k0} slots per item segment.</p>")
        out.append(self.table("Exposure", ["Model", "ARP", "Coverage", "Gini", *[f"share {s}" for s in SEG]],
                              grouped(lambda v: [v, *[cell(v, "all", m, "s") for m in (f"arp@{k0}", f"coverage@{k0}", f"gini@{k0}")], *[cell(v, s, f"share@{k0}", "s") for s in SEG]])))
        return "".join(out)

    def evidence(self):
        tests = self.q("SELECT * FROM tests WHERE data_id=? AND family!='exploratory' ORDER BY id", (self.data_id,))
        out = ["<h2 id=evidence>Evidence</h2>"]
        if not tests:
            return "".join(out) + "<p>Run <code>python -m afhe stats</code>.</p>"
        s = self.db.stage_info("stats") or {}
        out.append(f'<p>Two-level paired bootstrap, seeds then users (item clusters for segment endpoints), {s.get("bootstrap", "")} resamples. Strongest baselines by validation: <b>{esc(str(s.get("strongest")))}</b>. Margin δ = {s.get("delta_rel")}. P1, P2, P4: Holm; P3: both components at α (intersection-union).</p>')
        strongest = s.get("strongest") or {}
        if isinstance(strongest, dict) and strongest:
            what = {"P1": "P1  Sparse Recall@50", "P2": "P2  Cold Recall@20 (cold-only pool)", "P3": "P3  overall NDCG@10", "P3m": "P3  warm-macro NDCG@10"}
            out.append(self.table("Strongest baselines (chosen on validation)", ["Endpoint", "Strongest baseline"], [[what.get(k, k), v or "none evaluated"] for k, v in strongest.items()]))
        rel = lambda t: t["estimate"] if t["endpoint"] == "P3" else json.loads(t["detail"] or "{}").get("relative_gain")
        sc = max([abs(rel(t) or 0) for t in tests] + [1e-9])
        rows = [[t["endpoint"], t["model"], t["baseline"] or "", f'{t["metric"]} / {t["segment"]}', f'{t["n"]:,}', f4(t["estimate"]),
                 {"t": pct(rel(t)), "div": rel(t) / sc} if rel(t) is not None else "", f'[{f4(t["ci_lo"])}, {f4(t["ci_hi"])}]',
                 f4(t["p"]) if t["p"] is not None else "", {"t": f4(t["p_holm"]), "bar": 1 - min(t["p_holm"], 1.0), "tone": "s"} if t["p_holm"] is not None else "", verdict(t["verdict"])] for t in tests]
        out.append(self.table("Endpoints", ["Endpoint", "Model", "Baseline", "Metric / segment", "n", "Estimate", "Relative to baseline", "95% interval", "p", "p Holm", "Verdict"], rows))
        out.append('<p class="sub">Relative to baseline: blue bar to the right means better, orange to the left worse. The p Holm bar is longer for stronger evidence (smaller p).</p>')
        ex = self.q("SELECT * FROM tests WHERE data_id=? AND family='exploratory' AND endpoint LIKE 'E:%' ORDER BY id", (self.data_id,))
        if ex:
            m = max(abs(t["estimate"]) for t in ex) or 1e-9
            out.append("<h3>Exploratory comparisons of the accuracy model (not corrected)</h3>")
            out.append(self.table("Exploratory", ["Comparison", "Baseline", "Estimate", "95% interval", "Verdict"],
                                  [[t["endpoint"][2:], t["baseline"], {"t": f4(t["estimate"]), "div": t["estimate"] / m}, f'[{f4(t["ci_lo"])}, {f4(t["ci_hi"])}]', verdict(t["verdict"])] for t in ex]))
        return "".join(out)

    def ablations(self):
        out = ["<h2 id=ablations>Ablations</h2>"]
        rows = self.q("SELECT * FROM tests WHERE data_id=? AND endpoint LIKE 'A:%' ORDER BY id", (self.data_id,))
        if not rows:
            return "".join(out) + "<p>No ablation comparisons yet.</p>"
        by = {}
        for t in rows:
            by.setdefault((t["endpoint"][2:], t["baseline"]), {})[t["segment"]] = t
        out.append("<p class=sub>Difference in overall NDCG@10 and in Sparse Recall@50 of each variant against its reference (afhe for the thesis model, afhe_acc for the accuracy model), with 95% intervals. "
                   "Orange: the variant is worse, so the part that was removed or changed helps. Blue: the variant is better.</p>")
        out.append(legend([("variant better than reference", BLUE), ("variant worse than reference", ORANGE), ("no clear difference", SLATE)]))
        out.append(self.ablation_forest(by))
        sc = {s: max([abs(seg[s]["estimate"]) for seg in by.values() if s in seg] + [1e-9]) for s in ("all", "sparse")}
        tr = []
        for (v, base), seg in by.items():
            row = [v, base]
            for s in ("all", "sparse"):
                t = seg.get(s)
                row += [{"t": f'{t["estimate"]:+.4f}', "div": t["estimate"] / sc[s], "sub": f'[{t["ci_lo"]:+.4f}, {t["ci_hi"]:+.4f}]'} if t else "", verdict(t["verdict"]) if t else ""]
            tr.append(row)
        out.append("<details open><summary>Numbers</summary>" + self.table("Ablations", ["Variant", "Reference", "All targets (NDCG@10)", "Verdict", "Sparse targets (Recall@50)", "Verdict"], tr, cls="abl") + "</details>")
        return "".join(out)

    def operating(self):
        out = ["<h2 id=operating>Operating point and dominance</h2>"]
        rows = self.q("SELECT r.variant, o.view, AVG(o.gamma) g, SUM(o.feasible) f, COUNT(*) n, MAX(o.ref) ref FROM operating o JOIN runs r ON r.id = o.run_id "
                      "WHERE r.data_id=? GROUP BY r.variant, o.view ORDER BY r.variant, o.view", (self.data_id,))
        if not rows:
            return "".join(out) + "<p>No operating points yet. Run <code>python -m afhe eval</code>.</p>"
        out.append("<p class=sub>Strength of the additive item term (gamma for the prior of the proposed model, w for the +P / +C / +B views of baselines), chosen on validation: the largest "
                   "Sparse Recall@50 whose overall and warm-macro NDCG@10 stay within the margin of the reference R (thesis 7.10). Infeasible = no strength met the margin; the model is then reported at 0.</p>")
        out.append(self.table("Operating points", ["Model", "View", "Strength (mean over seeds)", "Feasible runs", "Reference R"],
                              [[x["variant"], {"": "model itself", "p": "+P", "c": "+C", "b": "+B"}.get(x["view"], x["view"]), f'{x["g"]:.2f}', f'{x["f"]} of {x["n"]}', x["ref"]] for x in rows]))
        dom = self.q("SELECT * FROM dominance WHERE data_id=? AND dominates=1 ORDER BY model, other", (self.data_id,))
        out.append("<h3>Pareto dominance on (overall NDCG@10, Sparse Recall@50)</h3>")
        out.append(self.table("Dominance", ["Model", "dominates", "Difference NDCG@10", "Difference Sparse Recall@50"], [[d["model"], d["other"], f4(d["d_all"]), f4(d["d_sparse"])] for d in dom])
                   if dom else "<p>No model dominates another one.</p>")
        st = self.q("SELECT model, key, value FROM strata WHERE data_id=? AND kind='count' AND metric='ndcg@10' ORDER BY model, key", (self.data_id,))
        if st:
            lab, by = ("0", "1", "2", "3", "4", "5", "6-10", "11-20", "21-50", ">50"), {}
            for x in st:
                by.setdefault(x["model"], {})[x["key"]] = x["value"]
            out.append("<h3>Warm-up curve: NDCG@10 by training count of the target item</h3>")
            out.append(self.table("Warm-up", ["Model", *lab], [[m, *[f4(v.get(k)) for k in range(len(lab))]] for m, v in by.items()]))
        out += [self.frontier(), self.k_curves(), self.pool_table(), self.seed_table()]
        return "".join(out)

    def frontier(self):
        """gamma-frontier (thesis 7.10): overall NDCG@10 against Sparse Recall@50 while the strength of the item term grows from 0 (left end of each line to its right end)."""
        rows = self.q("SELECT r.variant, f.view, f.gamma, f.segment, AVG(f.value) v FROM frontier f JOIN runs r ON r.id = f.run_id WHERE f.split='test' AND r.data_id=? "
                      "AND ((f.segment='all' AND f.metric='ndcg@10') OR (f.segment='sparse' AND f.metric='recall@50')) GROUP BY r.variant, f.view, f.gamma, f.segment ORDER BY f.gamma", (self.data_id,))
        points = {}
        for r in rows:
            points.setdefault((r["variant"], r["view"]), {}).setdefault(r["gamma"], {})[r["segment"]] = r["v"]
        suffix, series = {"": "", "p": "+P", "c": "+C", "b": "+B"}, {}
        for (variant, view), by_gamma in points.items():
            line = [(v["all"], v["sparse"]) for _, v in sorted(by_gamma.items()) if len(v) == 2]
            if len(line) > 1:
                series[variant + suffix.get(view, view)] = line
        keep = (["afhe"] if "afhe" in series else []) + [n for n in series if n.endswith("+P")][:6]
        if not keep:
            return ""
        return ("<h3>Frontier: overall NDCG@10 against Sparse Recall@50 as the item term grows</h3><p class=sub>One line per model; every point is one strength on the grid "
                "(mean over seeds, test). A model that only buys Sparse recall with the prior moves left as it moves up; AFHE should reach higher at the same NDCG.</p>"
                + self.lines({n: series[n] for n in keep}, "overall NDCG@10", "Sparse Recall@50"))

    def k_curves(self):
        """Sparse Recall@K for the cut-offs of eval.ks: the afhe curve and the five strongest others at the largest K."""
        rows = self.q("SELECT r.variant, m.metric, AVG(m.value) v FROM metrics m JOIN runs r ON r.id = m.run_id WHERE m.split='test' AND m.segment='sparse' AND m.metric LIKE 'recall@%' "
                      "AND r.kind='final' AND r.data_id=? GROUP BY r.variant, m.metric", (self.data_id,))
        curves = {}
        for r in rows:
            curves.setdefault(r["variant"], []).append((int(r["metric"].split("@")[1]), r["v"]))
        curves = {v: sorted(c) for v, c in curves.items() if len(c) > 1}
        others = sorted((v for v in curves if v != "afhe"), key=lambda v: -curves[v][-1][1])[:5]
        keep = [v for v in ["afhe", *others] if v in curves]
        return ("<h3>Sparse Recall@K</h3>" + self.lines({v: curves[v] for v in keep}, "K", "Sparse Recall@K")) if keep else ""

    def pool_table(self):
        """Ranking quality of cold targets in the two pools (thesis 6.5, 7.14): CWP, mean percentile rank, Recall@20 inside the cold-only pool."""
        rows = self.q("SELECT r.variant, m.split, m.segment, m.metric, AVG(m.value) v FROM metrics m JOIN runs r ON r.id = m.run_id WHERE r.kind='final' AND r.data_id=? AND "
                      "((m.split='test' AND ((m.segment='cold' AND m.metric IN ('cwp', 'mpr')) OR (m.segment='all' AND m.metric='mpr'))) "
                      "OR (m.split='test_coldpool' AND m.segment='cold' AND m.metric IN ('recall@20', 'mpr'))) GROUP BY r.variant, m.split, m.segment, m.metric", (self.data_id,))
        by = {}
        for r in rows:
            by.setdefault(r["variant"], {})[(r["split"], r["segment"], r["metric"])] = r["v"]
        cols = (("CWP (cold)", ("test", "cold", "cwp")), ("MPR all", ("test", "all", "mpr")), ("MPR cold", ("test", "cold", "mpr")),
                ("Cold-pool Recall@20", ("test_coldpool", "cold", "recall@20")), ("Cold-pool MPR", ("test_coldpool", "cold", "mpr")))
        body = [[v, *[f4(m.get(key)) for _, key in cols]] for v, m in sorted(by.items(), key=lambda x: -(x[1].get(cols[0][1]) or 0))]
        return ("<h3>Cold targets: CWP, MPR and the cold-only pool</h3><p class=sub>CWP = share of warm candidates a cold target outranks (0.5 = chance, higher is better). "
                "MPR = mean rank / pool size (lower is better).</p>" + self.table("Cold pools", ["Model", *[c for c, _ in cols]], body)) if body else ""

    def seed_table(self):
        """Seed-to-seed variation of the final runs (thesis 7.15: the non-inferiority margin must exceed twice this)."""
        rows = self.q("SELECT r.variant, r.seed, m.segment, m.metric, m.value FROM metrics m JOIN runs r ON r.id = m.run_id WHERE m.split='test' AND r.kind='final' AND r.data_id=? "
                      "AND ((m.segment='all' AND m.metric='ndcg@10') OR (m.segment='sparse' AND m.metric='recall@50'))", (self.data_id,))
        values = {}
        for r in rows:
            values.setdefault((r["variant"], r["segment"]), []).append(r["value"])
        models = sorted({v for v, _ in values})
        sd = lambda xs: (sum((x - sum(xs) / len(xs)) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 if len(xs) > 1 else None
        cell = lambda xs: "" if not xs else f'{sum(xs) / len(xs):.4f} +- {f4(sd(xs))}' if sd(xs) is not None else f4(xs[0])
        body = [[v, len(values.get((v, "all"), [])), cell(values.get((v, "all"))), cell(values.get((v, "sparse")))] for v in models]
        return "<h3>Seed variation</h3>" + self.table("Seeds", ["Model", "Final runs", "NDCG@10 (mean +- sd)", "Sparse Recall@50 (mean +- sd)"], body) if body else ""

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
            m = max(h["objective"] for h in hp) or 1.0
            out.append("<h3>Tuned hyper-parameters (same random-search budget per model, validation only)</h3>")
            out.append(self.table("Tuned hyper-parameters", ["Model", "Trials", "Objective", "Chosen values"],
                                  [[h["variant"], h["trials"], {"t": f4(h["objective"]), "bar": h["objective"] / m}, h["hp"] if h["hp"] != "{}" else "defaults"] for h in hp], text=True))
        runs = self.q("SELECT variant, COUNT(*) n, AVG(val_warm) w, AVG(val_cold) c, AVG(best_epoch) e, AVG(seconds) s, AVG(n_params) p FROM runs WHERE kind='final' AND data_id=? "
                      "GROUP BY variant ORDER BY MIN(id)", (self.data_id,))
        if runs:
            mx = lambda k: max(r[k] or 0 for r in runs) or 1.0
            out.append("<h3>Final runs (mean over seeds)</h3>")
            out.append(self.table("Final runs", ["Model", "Seeds", "Validation NDCG@10 warm", "Validation NDCG@10 cold", "Best epoch", "Time per run", "Parameters"],
                                  [[r["variant"], r["n"], {"t": f4(r["w"]), "bar": r["w"] / mx("w")}, {"t": f4(r["c"]), "bar": r["c"] / mx("c")}, f'{r["e"]:.1f}',
                                    {"t": f'{r["s"] / 60:.1f} min', "bar": r["s"] / mx("s"), "tone": "s"}, {"t": f'{int(r["p"]):,}', "bar": r["p"] / mx("p"), "tone": "s"}] for r in runs]))
            series = {}
            for v in [v for v in ("sasrec", "sasrec_text", "lightgcn", "concat_fusion", "afhe", "afhe_acc") if v in {r["variant"] for r in runs}]:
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
        mx = lambda k: max((r[k] or 0) for r in rows) or 1.0
        bar = lambda r, k, t: {"t": t, "bar": (r[k] or 0) / mx(k), "tone": "s"}
        out.append("<p class=sub>Bars compare models within a column; shorter is cheaper.</p>")
        out.append(self.table("Efficiency", ["Model", "Parameters", "Training s per epoch", "ms per 1,000 pairs", "ms per user, full ranking", "GPU MB", "Device"],
                              [[r["variant"], bar(r, "n_params", f'{r["n_params"]:,}'), bar(r, "train_sec_epoch", f'{r["train_sec_epoch"]:.1f}' if r["train_sec_epoch"] else ""),
                                bar(r, "ms_per_1000_pairs", f'{r["ms_per_1000_pairs"]:.2f}'), bar(r, "ms_per_user_full", f'{r["ms_per_user_full"]:.2f}'),
                                bar(r, "gpu_mb", f'{r["gpu_mb"]:.0f}') if r["gpu_mb"] else "", r["device"]] for r in rows]))
        return "".join(out)

    def models(self):
        rows = self.q("SELECT r.variant, COUNT(*) n, SUM(m.bytes) b FROM models m JOIN runs r ON r.id = m.run_id WHERE r.kind='final' GROUP BY r.variant ORDER BY MIN(r.id)")
        size = os.path.getsize(self.db.path) / 1e6
        out = [f"<h2 id=models>Models</h2><p>Trained weights are stored in the database ({size:.1f} MB in total). Each stored model rebuilds exactly from its configuration snapshot.</p>"]
        if rows:
            m = max(r["b"] for r in rows) or 1
            out.append(self.table("Stored models", ["Model", "Stored runs", "Weights"], [[r["variant"], r["n"], {"t": f'{r["b"] / 1e6:.2f} MB', "bar": r["b"] / m, "tone": "s"}] for r in rows]))
        out.append("<details><summary>Load a model in Python</summary><pre>from afhe import config as C\nfrom afhe.db import Db, db_path\nfrom afhe.data import load_data\nfrom afhe.s5_train import restore\n\n"
                   "cfg = C.load(profile='cpu'); db = Db(db_path(cfg)); data = load_data(db, cfg)\nrun_id = db.scalar(\"SELECT id FROM runs WHERE variant='afhe_acc' AND kind='final' ORDER BY seed LIMIT 1\")\nmodel, run_cfg = restore(db, run_id, data)</pre></details>")
        return "".join(out)

    def logs(self, n=None):
        n = n if n is not None else (50 if self.compact else 200)
        rows = self.q("SELECT ts, stage, level, msg FROM log ORDER BY id DESC LIMIT ?", (n,))[::-1]
        body = "\n".join(f'{r["ts"]}  [{r["stage"]}] {"" if r["level"] == "INFO" else r["level"] + ": "}{r["msg"]}' for r in rows)
        total = self.db.scalar("SELECT COUNT(*) FROM log")
        return f'<h2 id=logs>Logs</h2><p class="sub">Last {len(rows)} of {total} lines. Full text at <a href="/logs.txt">/logs.txt</a>.</p><pre>{esc(body)}</pre>'

    def config(self):
        c = {k: v for k, v in self.cfg.items() if k not in ("pinned",)}
        rows = [[esc(k), esc(str(v))] for k, v in flat(c).items()]
        return f'<h2 id=config>Configuration</h2><p class="sub">Snapshot of the most recent run configuration. Every run stores its own snapshot in the database.</p>{self.table("Configuration", ["Option", "Value"], rows, text=True)}'

    # ------------------------------------------------------------------ AI-readable export
    @staticmethod
    def _ai_cell(value):
        if isinstance(value, H):
            return re.sub(r"<[^>]+>", "", str(value))
        if isinstance(value, dict):
            return {k: v for k, v in value.items() if k in ("t", "sub", "bar", "tone", "div", "best")}
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return str(value)

    def ai_data(self):
        """Structured report values plus the underlying non-blob analytical records."""
        report_tables = []
        for title, headers, rows in self.tables:
            clean_rows = []
            for row in rows:
                if isinstance(row, tuple) and row and row[0] == "group":
                    clean_rows.append({"group": row[1]})
                else:
                    clean_rows.append([self._ai_cell(cell) for cell in row])
            report_tables.append({"title": title, "columns": headers, "rows": clean_rows})

        # Include the source rows behind tables and plots. Exclude model weights,
        # embeddings, user identifiers and raw interaction/item text.
        queries = {
            "runs": ("SELECT id, name, variant, family, kind, seed, trial, hp, data_id, status, finished, seconds, best_epoch, val_warm, val_cold, n_params FROM runs WHERE data_id=? ORDER BY id", (self.data_id,)),
            "metrics": ("SELECT r.variant, r.seed, m.split, m.segment, m.metric, m.value, m.n FROM metrics m JOIN runs r ON r.id=m.run_id WHERE r.data_id=? ORDER BY r.variant, r.seed, m.split, m.segment, m.metric", (self.data_id,)),
            "epochs": ("SELECT r.variant, r.seed, e.epoch, e.loss, e.val_warm, e.val_cold, e.seconds FROM epochs e JOIN runs r ON r.id=e.run_id WHERE r.data_id=? ORDER BY r.variant, r.seed, e.epoch", (self.data_id,)),
            "tests": ("SELECT endpoint, family, model, baseline, metric, segment, n, estimate, ci_lo, ci_hi, p, p_holm, p_bh, verdict, detail FROM tests WHERE data_id=? ORDER BY id", (self.data_id,)),
            "hypotheses": ("SELECT id, statement, verdict, evidence FROM hypotheses WHERE data_id=? ORDER BY id", (self.data_id,)),
            "gate": ("SELECT r.variant, r.seed, g.grp, g.key, g.g_l, g.g_m, g.g_g, g.var_l, g.var_m, g.var_g, g.entropy, g.n FROM gate g JOIN runs r ON r.id=g.run_id WHERE r.data_id=? ORDER BY r.variant, r.seed, g.grp, g.key", (self.data_id,)),
            "operating": ("SELECT r.variant, r.seed, o.view, o.gamma, o.feasible, o.ref, o.info FROM operating o JOIN runs r ON r.id=o.run_id WHERE r.data_id=? ORDER BY r.variant, r.seed, o.view", (self.data_id,)),
            "frontier": ("SELECT r.variant, r.seed, f.view, f.split, f.gamma, f.segment, f.metric, f.value FROM frontier f JOIN runs r ON r.id=f.run_id WHERE r.data_id=? ORDER BY r.variant, r.seed, f.view, f.split, f.gamma, f.segment, f.metric", (self.data_id,)),
            "dominance": ("SELECT model, other, d_all, lo_all, d_sparse, lo_sparse, dominates FROM dominance WHERE data_id=? ORDER BY model, other", (self.data_id,)),
            "strata": ("SELECT model, kind, key, metric, value, n FROM strata WHERE data_id=? ORDER BY model, kind, key, metric", (self.data_id,)),
            "best_hyperparameters": ("SELECT variant, hp, objective, trials FROM best_hp WHERE data_id=? ORDER BY variant", (self.data_id,)),
            "efficiency": ("SELECT variant, run_id, n_params, train_sec_epoch, ms_per_1000_pairs, ms_per_user_full, gpu_mb, device FROM efficiency ORDER BY variant", ()),
            "logs_last_1000": (f"SELECT ts, stage, level, msg, run_id FROM log ORDER BY id DESC LIMIT {100 if self.compact else 1000}", ()),
        }
        source_data = {name: self.q(sql, args) for name, (sql, args) in queries.items()}
        stages = {}
        for stage in STAGE_ORDER:
            row = self.db.stage_get(stage)
            if row:
                stages[stage] = dict(row)
        return {
            "schema": "afhe-report-ai-v1",
            "description": "Machine-readable companion data embedded in the AFHE-Rec HTML report. Values are from the experiment database; missing records are not zero.",
            "data_id": self.data_id,
            "profile": self.cfg.get("profile"),
            "configuration": self.cfg,
            "stages": stages,
            "report_tables": report_tables,
            "source_data": source_data,
            "interpretation_notes": [
                "Metrics are grouped by model variant, seed, split, segment and metric.",
                "Confidence intervals and p-values are stored in tests; verdicts are the recorded statistical decisions.",
                "Frontier rows contain the plotted gamma trade-off values.",
                "Gate rows contain the plotted branch weights and entropy.",
                "Epoch rows contain the underlying validation/loss curves.",
                "Binary model weights, embeddings, raw user identifiers and raw interaction records are intentionally excluded."
            ]
        }

    @staticmethod
    def _semantic_svg_markup(fragment):
        """Create a compact semantic tree for every inline SVG without adding experiment records."""
        def enrich(match):
            raw = match.group(0)
            try:
                root = ET.fromstring(raw)
            except ET.ParseError:
                return raw
            label = root.attrib.get("aria-label", "Report chart")
            root.set("data-chart", re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-"))
            root.set("data-chart-tree", "layers-rows-columns")
            root.set("data-row-label", "all chart rows")
            root.set("data-column-label", "all chart columns")
            title = ET.Element("title")
            title.text = label
            desc = ET.Element("desc")
            title.set("data-row-label", "all chart rows")
            title.set("data-column-label", "all chart columns")
            desc.text = ("Hierarchical chart: each layer separates plotted geometry from text labels; "
                         "each row group contains elements aligned at the same vertical coordinate; "
                         "each column group contains elements aligned at the same horizontal coordinate. "
                         "Element data-value attributes expose displayed values; geometry attributes expose "
                         "the plotted coordinates and dimensions. Row and column groups describe visual "
                         "alignment, not necessarily source-table records.")
            root.insert(0, title)
            root.insert(1, desc)

            layers = {
                "geometry": ET.Element("g", {"role": "group", "data-svg-layer": "geometry",
                                             "data-row-label": "all chart rows", "data-column-label": "all chart columns",
                                             "aria-label": "Plotted marks, bars, intervals, axes and reference lines"}),
                "labels": ET.Element("g", {"role": "group", "data-svg-layer": "labels",
                                           "data-row-label": "all chart rows", "data-column-label": "all chart columns",
                                           "aria-label": "Axis titles, series names, category labels and displayed values"})
            }

            def coordinate(node, names):
                for name in names:
                    value = node.get(name)
                    if value is not None:
                        try:
                            return float(value)
                        except (TypeError, ValueError):
                            return None
                return None

            buckets = {name: {} for name in layers}

            def aligned_key(groups, value, tolerance):
                if value is None:
                    return "unpositioned"
                existing = [float(key) for key in groups if key != "unpositioned"]
                nearest = min(existing, key=lambda item: abs(item - value), default=None)
                if nearest is not None and abs(nearest - value) <= tolerance:
                    return f"{nearest:.1f}"
                return f"{value:.1f}"

            def split_group(node):
                """Duplicate structural <g> wrappers so nested labels and marks enter separate layers."""
                tag = node.tag.rsplit("}", 1)[-1]
                if tag in ("text", "tspan"):
                    return None, node
                if tag != "g":
                    return node, None
                geometry = ET.Element(node.tag, dict(node.attrib))
                labels = ET.Element(node.tag, dict(node.attrib))
                geometry.text = labels.text = node.text
                geometry.tail = labels.tail = node.tail
                for nested in list(node):
                    geom_child, label_child = split_group(nested)
                    if geom_child is not None:
                        geometry.append(geom_child)
                    if label_child is not None:
                        labels.append(label_child)
                return (geometry if len(geometry) else None,
                        labels if len(labels) else None)

            for original in list(root)[2:]:
                root.remove(original)
                geometry_child, labels_child = split_group(original)
                for layer_name, child in (("geometry", geometry_child), ("labels", labels_child)):
                    if child is None:
                        continue
                    tag = child.tag.rsplit("}", 1)[-1]
                    x = coordinate(child, ("x", "cx", "x1"))
                    y = coordinate(child, ("y", "cy", "y1"))
                    if tag == "polyline" and child.get("points"):
                        try:
                            first = child.get("points").strip().split()[0].split(",")
                            x, y = float(first[0]), float(first[1])
                        except (ValueError, IndexError):
                            pass
                    row_key = aligned_key(buckets[layer_name], y, 18.0)
                    row_bucket = buckets[layer_name].setdefault(row_key, {})
                    col_key = aligned_key(row_bucket, x, 30.0)
                    child.set("data-svg-element", {
                        "line": "line-or-interval", "rect": "bar-or-segment",
                        "circle": "point-or-estimate", "polyline": "series-line",
                        "text": "chart-label", "tspan": "chart-label-fragment"
                    }.get(tag, tag))
                    if tag in ("text", "tspan"):
                        child.set("data-value", "".join(child.itertext()).strip())
                        child.set("data-label-role", "displayed-text")
                    else:
                        child.set("data-geometry", json.dumps(
                            {k: v for k, v in child.attrib.items() if not k.startswith("data-")},
                            ensure_ascii=False, separators=(",", ":")))
                    if x is not None:
                        child.set("data-svg-x", f"{x:g}")
                    if y is not None:
                        child.set("data-svg-y", f"{y:g}")
                    row_bucket.setdefault(col_key, []).append(child)

            for layer_name, layer in layers.items():
                for row_index, (row_key, columns) in enumerate(sorted(
                        buckets[layer_name].items(),
                        key=lambda item: (item[0] == "unpositioned",
                                          float(item[0]) if item[0] != "unpositioned" else 0))):
                    row_group = ET.SubElement(layer, "g", {
                        "role": "group", "data-svg-row-index": str(row_index),
                        "data-svg-row-coordinate": row_key,
                        "aria-label": ("Unpositioned" if row_key == "unpositioned"
                                       else f"Chart row aligned at y={row_key}")
                    })
                    for col_index, (col_key, nodes) in enumerate(sorted(
                            columns.items(),
                            key=lambda item: (item[0] == "unpositioned",
                                              float(item[0]) if item[0] != "unpositioned" else 0))):
                        col_group = ET.SubElement(row_group, "g", {
                            "role": "group", "data-svg-column-index": str(col_index),
                            "data-svg-column-coordinate": col_key,
                            "aria-label": ("Unpositioned column" if col_key == "unpositioned"
                                           else f"Chart column aligned at x={col_key}")
                        })
                        for node in nodes:
                            col_group.append(node)

            # Resolve visible text labels once, then copy row/column context onto every
            # SVG element (including nested groups and their descendants).
            label_nodes = []
            for node in layers["labels"].iter():
                if node is layers["labels"] or node.tag.rsplit("}", 1)[-1] not in ("text", "tspan"):
                    continue
                lx = coordinate(node, ("x", "cx", "x1"))
                ly = coordinate(node, ("y", "cy", "y1"))
                if lx is None or ly is None:
                    continue
                node.set("data-svg-x", f"{lx:g}")
                node.set("data-svg-y", f"{ly:g}")
                text_value = node.get("data-value") or "".join(node.itertext()).strip()
                if text_value:
                    label_nodes.append((lx, ly, text_value, node.get("data-label-role", "displayed-text")))

            def add_inherited_context(node, inherited_row=None, inherited_column=None):
                tag = node.tag.rsplit("}", 1)[-1]
                nx = coordinate(node, ("x", "cx", "x1"))
                ny = coordinate(node, ("y", "cy", "y1"))
                if tag == "polyline" and node.get("points"):
                    try:
                        first = node.get("points").strip().split()[0].split(",")
                        nx, ny = float(first[0]), float(first[1])
                    except (ValueError, IndexError):
                        pass
                if nx is None:
                    nx = float("nan")
                else:
                    node.set("data-svg-x", f"{nx:g}")
                if ny is None:
                    ny = float("nan")
                else:
                    node.set("data-svg-y", f"{ny:g}")
                row_label = node.get("data-row-label") or inherited_row
                column_label = node.get("data-column-label") or inherited_column
                if not row_label and ny == ny:
                    same_row = [(lx, value) for lx, ly, value, role in label_nodes if abs(ly - ny) <= 18.0]
                    if same_row:
                        row_label = min(same_row, key=lambda item: item[0])[1]
                if not column_label and nx == nx:
                    headers = [(abs(lx - nx), value) for lx, ly, value, role in label_nodes
                               if ly < ny - 18.0 and role not in ("row", "row-values")]
                    if headers:
                        column_label = min(headers, key=lambda item: item[0])[1]
                    else:
                        nearby = [(abs(lx - nx), value) for lx, ly, value, role in label_nodes
                                  if abs(lx - nx) <= 30.0 and role not in ("row", "row-values")]
                        column_label = min(nearby, key=lambda item: item[0])[1] if nearby else None
                if tag in ("text", "tspan"):
                    node.set("data-svg-element", "chart-label" if tag == "text" else "chart-label-fragment")
                    node.set("data-value", "".join(node.itertext()).strip())
                    node.set("data-label-role", node.get("data-label-role", "displayed-text"))
                elif not node.get("data-svg-element"):
                    node.set("data-svg-element", tag)
                if tag not in ("text", "tspan") and not node.get("data-geometry"):
                    node.set("data-geometry", json.dumps(
                        {k: v for k, v in node.attrib.items() if not k.startswith("data-")},
                        ensure_ascii=False, separators=(",", ":")))
                # Resolve children first so a structural row/column group can inherit
                # the most specific labels exposed by its contained chart elements.
                for child in list(node):
                    add_inherited_context(child, row_label, column_label)
                if tag == "g":
                    for attr in ("data-row-label", "data-column-label"):
                        current = row_label if attr == "data-row-label" else column_label
                        if not current:
                            counts = {}
                            for descendant in node.iter():
                                value = descendant.get(attr)
                                if value and value != label:
                                    counts[value] = counts.get(value, 0) + 1
                            if counts:
                                if len(counts) > 1:
                                    resolved = "multiple rows" if attr == "data-row-label" else "multiple columns"
                                else:
                                    resolved = next(iter(counts))
                                if attr == "data-row-label":
                                    row_label = resolved
                                else:
                                    column_label = resolved
                                for descendant in node.iter():
                                    if descendant.get(attr) in (None, label):
                                        descendant.set(attr, resolved)
                node.set("data-row-label", row_label or label)
                node.set("data-column-label", column_label or label)
                if node.get("data-svg-row-coordinate") and row_label and row_label != label:
                    node.set("aria-label", "Row " + row_label)
                if node.get("data-svg-column-coordinate") and column_label and column_label != label:
                    node.set("aria-label", "Column " + column_label)

            for layer in layers.values():
                for child in list(layer):
                    add_inherited_context(child)

            def describe_element(node):
                item = {
                    "type": node.get("data-svg-element") or node.tag.rsplit("}", 1)[-1],
                    "row_label": node.get("data-row-label"),
                    "column_label": node.get("data-column-label"),
                    "value": node.get("data-value"),
                    "values": node.get("data-values"),
                    "value_format": node.get("data-value-format"),
                    "ci_low": node.get("data-ci-low"),
                    "ci_high": node.get("data-ci-high"),
                    "series": node.get("data-series"),
                    "x": node.get("data-svg-x"),
                    "y": node.get("data-svg-y"),
                    "geometry": node.get("data-geometry")
                }
                children = [describe_element(child) for child in list(node)]
                if children:
                    item["children"] = children
                return item

            metadata = ET.Element("metadata", {"data-chart-metadata": "true",
                                                "data-row-label": "all chart rows",
                                                "data-column-label": "all chart columns"})
            metadata.text = json.dumps({
                "chart": label,
                "layers": {
                    name: {
                        "rows": [{
                            "row_coordinate": row.get("data-svg-row-coordinate"),
                            "row_label": row.get("data-row-label"),
                            "columns": [{
                                "column_coordinate": col.get("data-svg-column-coordinate"),
                                "column_label": col.get("data-column-label"),
                                "elements": [describe_element(node) for node in list(col)]
                            } for col in list(row)]
                        } for row in list(layer)]
                    } for name, layer in layers.items()
                }
            }, ensure_ascii=False, separators=(",", ":"))
            root.insert(2, metadata)
            root.append(layers["geometry"])
            root.append(layers["labels"])
            # Ensure even chart title/description and structural wrappers carry
            # explicit chart-level context; specific row/column labels stay intact.
            for node in root.iter():
                if node.get("data-row-label") is None:
                    node.set("data-row-label", "all chart rows")
                if node.get("data-column-label") is None:
                    node.set("data-column-label", "all chart columns")
                if node.get("data-svg-element") is None:
                    node.set("data-svg-element", node.tag.rsplit("}", 1)[-1])
            return ET.tostring(root, encoding="unicode", short_empty_elements=True)
        return re.sub(r"<svg\b[^>]*>.*?</svg>", enrich, fragment, flags=re.S)

    # ------------------------------------------------------------------ page
    def page(self, include_ai=False):
        parts = [self.summary(), self.pipeline(), self.data_section(), self.results(), self.evidence(), self.ablations(), self.operating(), self.gate(), self.training(), self.efficiency(), self.models(), self.logs(), self.config()]
        parts[0] = '<section id="summary" class="report-section" data-report-section="summary" aria-label="Summary">' + parts[0] + "</section>"
        stages = "".join(f'<div><span>{s}</span><span>{(self.db.stage_get(s) or {"status": "-"})["status"]}</span></div>' for s in STAGE_ORDER)
        nav = "".join(f'<a href="#{a}">{b}</a>' for a, b in NAV)
        ai_section = ""
        ai_script = ""
        if include_ai:
            ai_data = self.ai_data()
            ai_json = json.dumps(ai_data, ensure_ascii=False, default=str, separators=(",", ":")).replace("</", "<\\/")
            ai_pretty = esc(json.dumps(ai_data, ensure_ascii=False, indent=2, default=str))
            ai_section = ('<section id="ai-readable-data"><h2>AI-readable data</h2><p class="sub">Structured tables and source analysis values are embedded as JSON in the application/json element with id <code>afhe-report-data</code>.</p>'
                          '<details><summary>Show machine-readable data</summary><pre>' + ai_pretty + '</pre></details></section>')
            ai_script = f'<script type="application/json" id="afhe-report-data">{ai_json}</script>'
        if self.semantic_html:
            section_names = ["summary", "pipeline", "data", "results", "evidence", "ablations", "operating-point",
                             "gate", "training", "efficiency", "models", "logs", "configuration"]
            for i in range(1, len(parts)):
                name = section_names[i] if i < len(section_names) else f"report-section-{i}"
                parts[i] = f'<section class="report-section" data-report-section="{name}" aria-label="{name.replace("-", " ").title()}">{parts[i]}</section>'
            parts = [self._semantic_svg_markup(p) for p in parts]
        css = re.sub(r"\s+", " ", CSS).strip() if self.compact else CSS
        semantic_meta = '<meta name="report-dom-semantics" content="Tables include captions and scoped column headers; SVG charts include titles and descriptions; no additional experiment data is embedded.">' if self.semantic_html else ""
        return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AFHE-Rec results</title><meta name="description" content="AFHE-Rec experiment report with semantically labelled sections, tables, rows, columns and chart values.">{semantic_meta}<style>{css}</style></head>'
                f'<body><nav class="rail" aria-label="Report section navigation" data-report-navigation="true"><b>AFHE-Rec</b><small>{esc(self.cfg.get("profile", ""))}</small>{nav}<div class="stages">{stages}</div></nav><main id="afhe-report" data-report-root="AFHE-Rec" data-profile="{esc(str(self.cfg.get("profile", "")))}" data-data-id="{esc(str(self.data_id or ""))}" aria-label="AFHE-Rec experiment report">{"".join(parts)}{ai_section}</main>'
                f'{ai_script}</body></html>')

    def markdown(self, max_bytes=5 * 1024 * 1024):
        """Export rich Markdown plus structured values, never exceeding max_bytes."""
        tables = [(title, headers, list(rows)) for title, headers, rows in self.tables]
        data = self.ai_data()
        data["description"] = ("Structured AFHE-Rec report values. Missing records are not zero; "
                               "arrays and rendered table rows may be shortened to keep this export "
                               "within the configured byte limit.")
        source = data.get("source_data", {})

        def cell_text(cell):
            if isinstance(cell, dict):
                value = str(cell.get("t", ""))
                if cell.get("sub"):
                    value += " " + str(cell["sub"])
            elif isinstance(cell, H):
                value = html.unescape(re.sub(r"<[^>]+>", "", str(cell)))
            else:
                value = html.unescape(str(cell))
            return re.sub(r"\s+", " ", value).replace("|", r"\|").strip()

        def table_rows_json(rows):
            result = []
            for row in rows:
                if isinstance(row, tuple) and row and row[0] == "group":
                    result.append({"group": row[1]})
                else:
                    result.append([self._ai_cell(cell) for cell in row])
            return result

        def render_base():
            out = []
            for title, headers, rows in tables:
                if title == "Configuration":
                    continue
                out.append(f"### {title}\n\n| " + " | ".join(cell_text(h) for h in headers) +
                           " |\n|" + "---|" * len(headers))
                for row in rows:
                    if isinstance(row, tuple):
                        out.append(f"| **{cell_text(row[1])}** |" + " |" * (len(headers) - 1))
                    else:
                        out.append("| " + " | ".join(cell_text(cell) for cell in row) + " |")
                out.append("")
            return "\n".join(out) + "\n"

        def render():
            data["report_tables"] = [
                {"title": title, "columns": headers, "rows": table_rows_json(rows)}
                for title, headers, rows in tables
            ]
            payload = json.dumps(data, ensure_ascii=False, indent=2, default=str)
            return (render_base() + "## AI-readable source data\n\n" +
                    chr(96) * 3 + "json\n" + payload + "\n" + chr(96) * 3 + "\n")

        result = render()
        while len(result.encode("utf-8")) > max_bytes:
            candidates = []
            for index, (title, headers, rows) in enumerate(tables):
                if len(rows) > 1:
                    candidates.append((len(json.dumps(table_rows_json(rows), ensure_ascii=False)), "table", index))
            for name, rows in source.items():
                if isinstance(rows, list) and len(rows) > 1:
                    candidates.append((len(json.dumps(rows, ensure_ascii=False, default=str)), "source", name))
            if not candidates:
                break
            _, kind, key = max(candidates, key=lambda item: item[0])
            if kind == "table":
                title, headers, rows = tables[key]
                keep = max(1, len(rows) // 2)
                removed = len(rows) - keep
                tables[key] = (title, headers, rows[:keep])
                truncated = data.setdefault("truncated_for_size_limit", {})
                name = "report_tables." + title
            else:
                rows = source[key]
                keep = max(1, len(rows) // 2)
                removed = len(rows) - keep
                source[key] = rows[-keep:] if key in ("logs_last_1000", "epochs") else rows[:keep]
                truncated = data.setdefault("truncated_for_size_limit", {})
                name = key
            truncated[name] = truncated.get(name, 0) + removed
            result = render()

        if len(result.encode("utf-8")) > max_bytes:
            # Last-resort bounded export: preserve headings/schema and make every
            # omitted record explicit rather than ever writing an oversized file.
            omitted = sum(len(rows) for _, _, rows in tables)
            omitted += sum(len(rows) for rows in data.get("source_data", {}).values() if isinstance(rows, list))
            tables = [(title, headers, []) for title, headers, _rows in tables]
            data["source_data"] = {}
            data["configuration"] = {"omitted": "size limit"}
            data["stages"] = {k: {"status": v.get("status")} for k, v in data.get("stages", {}).items()}
            data.setdefault("truncated_for_size_limit", {})["remaining_records"] = omitted
            result = render()
        if len(result.encode("utf-8")) > max_bytes:
            raise ValueError(f"Markdown report metadata alone exceeds the {max_bytes}-byte limit.")
        return result




def build(db, compact=False, include_ai=False, semantic_html=False):
    """Build a self-contained HTML report from an already-open database."""
    return Report(db, compact=compact, semantic_html=semantic_html).page(include_ai=include_ai)


def serve(cfg, host, port, open_browser, compact=False, include_ai=False, semantic_html=False):
    """Serve the live report, preserving the same rendering options as file exports."""
    path = db_path(cfg)

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            db = Db(path)
            try:
                if self.path.startswith("/logs.txt"):
                    body = "\n".join(
                        f'{r["ts"]}  [{r["stage"]}] {r["level"]}: {r["msg"]}'
                        for r in db.all("SELECT ts, stage, level, msg FROM log ORDER BY id")
                    ).encode("utf-8")
                    ctype = "text/plain; charset=utf-8"
                else:
                    body = build(db, compact=compact, include_ai=include_ai,
                                 semantic_html=semantic_html).encode("utf-8")
                    ctype = "text/html; charset=utf-8"
            finally:
                db.close()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = HTTPServer((host, port), H)
    url = f"http://127.0.0.1:{port}/"
    print(f"report for profile {cfg.profile}: {url}")
    if host in ("0.0.0.0", "::"):
        print(f"listening on all interfaces at port {port}; use your VM's port-forwarding/tunnel or public IP to access it remotely")
    else:
        print(f"listening on {host}:{port}")
    print("(Ctrl+C to stop; refresh the page after new runs)")
    if open_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
