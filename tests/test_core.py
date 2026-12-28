"""Unit tests for the pure, high-risk building blocks (python -m pytest -q from the repository root; needs torch, numpy, pytest).
They guard the properties the thesis relies on: segment definitions, statistics, leak-free graph, item-blocked folds, availability-masked gate."""
import dataclasses
import types
import numpy as np
import pytest
import torch
from afhe import config as C
from afhe.metrics import macro_weights
from afhe.s2_protocol import segment_ids
from afhe.s4_models import BIN_EDGES, Fuser, Graph, bin_of
from afhe.s5_fuse import fold_data, item_folds
from afhe.s8_stats import bh, boot_stat, holm, superiority


def test_segments_mass_mode():
    seg = types.SimpleNamespace(mode="mass", few_max=1, head_mass=0.5, mid_mass=0.3, tail_max=20, mid_max=100)
    counts = np.array([0, 50, 20, 10, 5, 3, 1, 1, 0])      # index 0 = padding, last item cold
    assert segment_ids(counts, seg).tolist() == [4, 0, 1, 1, 2, 2, 3, 3, 4]


def test_segments_count_mode():
    seg = types.SimpleNamespace(mode="count", few_max=5, head_mass=0.25, mid_mass=0.25, tail_max=20, mid_max=100)
    assert segment_ids(np.array([0, 200, 100, 21, 20, 6, 5, 1]), seg).tolist() == [4, 0, 1, 1, 2, 2, 3, 3]


def test_multiplicity_corrections():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert bh([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.04, 0.04])
    assert holm([0.5]) == [0.5] and bh([]) == []


def test_bootstrap_is_paired_and_centred():
    rng = np.random.default_rng(0)
    a = rng.random((3, 200))
    (m,) = boot_stat([a], None, 400, np.random.default_rng(1))
    assert abs(m.mean() - a.mean()) < 0.03
    r = superiority(a, a, None, 200, np.random.default_rng(2), 0.05)       # identical arrays: no difference at all
    assert r["estimate"] == 0 and r["ci_lo"] == 0 and r["ci_hi"] == 0
    r = superiority(a + 0.5, a, np.arange(200) % 20, 200, np.random.default_rng(3), 0.05)   # item-clustered, constant gain
    assert r["ci_lo"] == pytest.approx(0.5) and r["p"] < 0.05


def test_macro_weights_give_the_equal_weight_mean():
    seg = np.array([0, 0, 0, 1, 2, 2, 3, 4, 4])
    x = np.array([1.0, 1.0, 1.0, 4.0, 2.0, 4.0, 10.0, 99.0, 99.0])
    assert (macro_weights(seg) * x).mean() == pytest.approx(np.mean([1.0, 4.0, 3.0, 10.0]))   # cold users are not part of the macro mean


def test_count_bins():
    n = torch.tensor([0.0, 1, 2, 5, 6, 10, 11, 50, 51])
    assert bin_of(n).tolist() == [0, 1, 2, 5, 6, 6, 7, 8, 9] and len(BIN_EDGES) + 1 == 10


@dataclasses.dataclass
class _Protocol:      # the fields of s2_protocol.Protocol that the fold code touches
    train: list
    counts: np.ndarray
    ucount: np.ndarray
    n_items: int
    n_users: int


@dataclasses.dataclass
class _Data:
    p: _Protocol


def _toy_data(n_items=12, seed=0):
    rng = np.random.default_rng(seed)
    train = [(u, rng.integers(1, n_items + 1, 6).astype(np.int32)) for u in range(1, 9)]
    counts = np.bincount(np.concatenate([t for _, t in train]), minlength=n_items + 1).astype(np.int64)
    p = _Protocol(train, counts, np.array([0] + [len(t) for _, t in train]), n_items, 8)
    return _Data(p), p


def test_item_folds_are_balanced_and_blocked():
    data, p = _toy_data()
    fold = item_folds(p, 3, seed=0)
    warm = p.counts > 0
    assert (fold[~warm] == -1).all() and set(fold[warm]) <= {0, 1, 2}
    assert np.bincount(fold[warm]).max() - np.bincount(fold[warm]).min() <= 1


def test_fold_data_removes_every_interaction_of_the_fold_items():
    data, p = _toy_data()
    fold = item_folds(p, 3, seed=0)
    q = fold_data(data, fold, 1).p
    assert (q.counts[fold == 1] == 0).all()                                # the held-out items were never seen
    assert (q.counts[(fold != 1) & (p.counts > 0)] > 0).any()
    assert all(not np.isin(tr, np.where(fold == 1)[0]).any() for _, tr in q.train)


def test_leak_free_graph_ignores_masked_edges():
    """A supervised edge must not influence the graph that scores it: masking an edge = never having had it."""
    edges = np.array([[1, 1], [1, 2], [2, 2], [3, 3]], np.int64)
    g_all, g_cut = Graph(3, 3, 4, 2, edges, content_init=True), Graph(3, 3, 4, 2, edges[[0, 2, 3]], content_init=True)
    g_cut.U.weight.data.copy_(g_all.U.weight.data)
    xi0 = torch.randn(4, 4)
    a = g_all._propagate(0.0, xi0, torch.tensor([True, False, True, True]))
    b = g_cut._propagate(0.0, xi0, None)
    assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(a, b))


def test_gate_never_weights_an_unavailable_expert():
    """Proposition 2 of the thesis: the softmax runs over the available experts only, so the collaborative expert gets weight 0 on cold items."""
    cfg = C.load(profile="selftest", variant="afhe")
    n_items, B = 30, 4
    counts = np.concatenate([[0], np.arange(n_items) % 5]).astype(np.int64)       # items with n = 0 are cold
    data = types.SimpleNamespace(T=np.random.default_rng(0).normal(size=(n_items + 1, 24)).astype(np.float32), ntok=np.full(n_items + 1, 10.0), p=types.SimpleNamespace(counts=counts))
    fuser = Fuser(cfg, data).eval()
    cnt = torch.from_numpy(counts).float()
    parts = {"S": [torch.randn(B, n_items) for _ in range(3)], "cnt": cnt, "lam": cnt / (cnt + 5), "ucnt": torch.full((B,), 7.0), "b": None}
    hist = torch.randint(1, n_items + 1, (B, 5))
    _, _, g = fuser(parts, hist)
    cold = torch.from_numpy(counts[1:] == 0)
    assert cold.any() and (g[:, cold, 2] == 0).all()                        # expert index 2 = collaborative
    assert torch.allclose(g.sum(-1), torch.ones(B, n_items), atol=1e-5)      # renormalised over the available experts



def test_report_semantics_and_markdown_limit():
    """Every report table/SVG node has useful context; Markdown remains under its byte cap."""
    import xml.etree.ElementTree as ET
    from afhe.s9_report import H, Report

    class FakeDb:
        path = ":memory:"
        def stage_get(self, _name):
            return None
        def scalar(self, _sql, _args=()):
            return "{}"
        def all(self, _sql, _args=()):
            return []

    rep = Report(FakeDb(), semantic_html=True)
    table_html = rep.table("Semantic check", ["Model", "Decision", "Score"], [
        ["g8_no_calibration", H('<span class="pos">supported</span>'), {"t": "0.8123", "best": True}],
        ("group", "Ablations"),
        ["baseline", "reference", "0.8000"],
    ])
    table_root = ET.fromstring(table_html)
    cells = table_root.findall(".//td")
    assert len(cells) == 7
    assert all(cell.get("data-row-index") is not None and cell.get("data-column-index") is not None
               and cell.get("data-value") is not None for cell in cells)
    assert cells[1].get("data-cell-meta")
    assert cells[3].get("data-column-span") == "3"

    svg_samples = [
        rep.forest([("g8_no_calibration", "comparison", .12, .04, .20, "superior", "p=.01", False)], .03),
        rep.stacked([("g8_no_calibration", (.2, .3, .5))]),
        rep.lines({"model-A": [(1, .2), (2, .3)]}, "epoch", "NDCG@10"),
        rep.leaderboard(["g8_no_calibration"], {("g8_no_calibration", "all", "ndcg@10"): (.2, .01, 2)}, [("all", "All targets")]),
        rep.profile({"model-A": [.2, .3]}, ["head", "tail"]),
        rep.ablation_forest({("g8_no_calibration", "baseline"): {"all": {"estimate": .1, "ci_lo": .04, "ci_hi": .16}}}),
    ]
    for raw_svg in svg_samples:
        svg_root = ET.fromstring(rep._semantic_svg_markup(raw_svg))
        assert all(node.get("data-row-label") and node.get("data-column-label") for node in svg_root.iter())
        labels_layer = next(node for node in svg_root if node.get("data-svg-layer") == "labels")
        geometry_layer = next(node for node in svg_root if node.get("data-svg-layer") == "geometry")
        assert any(node.tag == "text" for node in labels_layer.iter()), "nested chart labels were not separated into the labels layer"
        assert any(node.tag in ("line", "rect", "circle", "polyline") for node in geometry_layer.iter()), "chart marks missing from geometry layer"
    gate_root = ET.fromstring(rep._semantic_svg_markup(svg_samples[1]))
    gate_bar = next(node for node in gate_root.iter("rect") if node.get("data-row-label") == "g8_no_calibration")
    assert gate_bar.get("data-column-label") == "semantic (L)"
    assert gate_bar.get("data-value") == "0.20000000"

    rep.tables = [("Large table", ["Key", "Value"], [[f"row-{i}", "x" * 500] for i in range(80)])]
    markdown = rep.markdown(max_bytes=8192)
    assert len(markdown.encode("utf-8")) <= 8192
    assert "| Key | Value |" in markdown and "AI-readable source data" in markdown

    rep.tables = [("Oversized single row", ["Value"], [["x" * 20000]])]
    bounded = rep.markdown(max_bytes=4096)
    assert len(bounded.encode("utf-8")) <= 4096
    assert "remaining_records" in bounded
