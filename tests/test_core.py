"""Unit tests for the pure, high-risk building blocks (python -m pytest -q from the repository root; needs torch, numpy, pytest).
They guard the properties the thesis relies on: segment definitions, statistics, leak-free graph, item-blocked folds, availability-masked gate."""
import dataclasses
import types
import numpy as np
import pytest
import torch
from afhe import config as C
from afhe.metrics import macro_weights
from afhe import governance
from afhe.metrics import set_rows
from afhe.s2_protocol import Protocol, build_future, build_temporal, segment_ids, with_validation
from afhe.s4_models import BIN_EDGES, Fuser, Graph, bin_of
from afhe.s5_fuse import fold_data, item_folds
from afhe.s7_behaviour import auc
from afhe.s8_stats import bh, boot_stat, holm, superiority
from afhe.s8_stats.hypotheses import shapley
from afhe.s8_stats.inference import kendall_tau


def test_segments_mass_mode():
    seg = types.SimpleNamespace(mode="mass", few_max=1, head_mass=0.5, mid_mass=0.3, tail_max=20, mid_max=100)
    counts = np.array([0, 50, 20, 10, 5, 3, 1, 1, 0])      # index 0 = padding, last item cold
    assert segment_ids(counts, seg).tolist() == [4, 0, 1, 1, 2, 2, 3, 3, 4]


def test_segments_count_mode():
    seg = types.SimpleNamespace(mode="count", few_max=5, head_mass=0.25, mid_mass=0.25, tail_max=20, mid_max=100)
    assert segment_ids(np.array([0, 200, 100, 21, 20, 6, 5, 1]), seg).tolist() == [4, 0, 1, 1, 2, 2, 3, 3]


def test_temporal_splits():
    """S2 keeps targets of organic new items (zero training count); S3 drops every target whose item did not exist at the training cutoff."""
    rows = np.array([(1, 1, 1), (1, 2, 2), (1, 3, 3), (1, 4, 7), (1, 5, 9), (2, 1, 1), (2, 2, 2), (2, 3, 4), (2, 4, 8), (2, 6, 10)], np.int64)
    seg = types.SimpleNamespace(mode="count", few_max=1, tail_max=5, mid_max=10)
    s2 = build_temporal(rows, 6, 50, seg, "s2", 0.5, 0.8)
    assert [(u, h.tolist(), t) for u, h, t in s2.val] == [(1, [1, 2, 3], 4), (2, [1, 2], 3)]
    assert [(u, h.tolist(), t) for u, h, t in s2.test] == [(1, [1, 2, 3, 4], 5), (2, [1, 2, 3, 4], 6)]
    assert s2.counts.tolist() == [0, 2, 2, 1, 0, 0, 0] and (s2.segment[[4, 5, 6]] == 4).all()     # new items are Cold: no training interaction
    s3 = build_temporal(rows, 6, 50, seg, "s3", 0.5, 0.8)
    assert [(u, t) for u, _, t in s3.val] == [(2, 3)] and s3.test == []


def test_refit_adds_the_validation_targets_and_keeps_the_segments():
    segment = np.array([4, 2, 2, 3, 4], np.int8)
    p = Protocol(2, 4, [(1, np.array([1, 2], np.int32)), (2, np.array([2, 3], np.int32))], [(1, np.array([1, 2]), 3), (2, np.array([2, 3]), 4)], [(1, np.array([1, 2, 3]), 4)],
                 np.array([0, 1, 2, 1, 0]), np.array([0, 2, 2]), segment, np.zeros(5, np.int8))
    q = with_validation(p)
    assert [tr.tolist() for _, tr in q.train] == [[1, 2, 3], [2, 3, 4]] and q.counts.tolist() == [0, 1, 2, 2, 1] and q.ucount.tolist() == [0, 3, 3]
    assert (q.segment == segment).all() and q.test == p.test and [tr.tolist() for _, tr in p.train] == [[1, 2], [2, 3]]      # the original is untouched


def test_auc_ties_and_orientation():
    assert auc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([True, True, False, False])) == 1.0
    assert auc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([True, True, False, False])) == 0.0
    assert auc(np.array([1.0, 1.0, 1.0, 1.0]), np.array([True, False, True, False])) == 0.5      # all tied = chance
    assert np.isnan(auc(np.array([1.0, 2.0]), np.array([True, True])))


def test_kendall_tau():
    assert kendall_tau([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0 and kendall_tau([1, 2, 3], [3, 2, 1]) == -1.0


def test_shapley_efficiency_and_symmetry():
    """The values add up to v(all) - v(empty); two experts that always contribute the same get the same value."""
    v = {frozenset(s): x for s, x in {"L": 1.0, "M": 1.0, "G": 0.0, "LM": 2.0, "LG": 1.0, "MG": 1.0, "LMG": 2.0}.items()}
    phi = shapley(v, "LMG", 0.0)
    assert sum(phi.values()) == pytest.approx(2.0) and phi["L"] == pytest.approx(phi["M"]) and phi["G"] == pytest.approx(0.0)


def test_future_window_protocol_and_set_metrics():
    seg = types.SimpleNamespace(mode="count", few_max=1, tail_max=5, mid_max=10)
    p = build_future({1: np.arange(1, 9, dtype=np.int32)}, 8, 50, seg, 2)
    assert [tr.tolist() for _, tr in p.train] == [[1, 2, 3, 4, 5]] and p.val[0][2] == 6 and p.test[0][1].tolist() == [1, 2, 3, 4, 5, 6] and p.test_sets == [[7, 8]]
    rows = {m: v for _, m, v, _ in set_rows(np.array([[1, 2, 3]]), [[2, 9]], [3])}
    assert rows["set_precision@3"] == pytest.approx(1 / 3) and rows["set_recall@3"] == pytest.approx(0.5) and rows["set_map@3"] == pytest.approx(0.25)
    assert rows["set_ndcg@3"] == pytest.approx((1 / np.log2(3)) / (1 + 1 / np.log2(3)))


def test_freeze_manifest_lists_every_experiment_and_its_tier():
    cfg = C.load(profile="selftest")
    m = governance.manifest(cfg)
    assert set(m["tiers"]) == set(cfg.train.variants) and set(m["tiers"].values()) <= {"core", "extended"} and m["tiers"]["afhe"] == "core"
    assert m["hypotheses"]["H8"] == "confirmatory" and m["hypotheses"]["H15"] == "exploratory" and len(m["config_hash"]) == 16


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
