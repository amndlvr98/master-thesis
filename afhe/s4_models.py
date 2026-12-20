"""STAGE 4  MODELS  (thesis 7.3-7.8, 7.11)
One network, `Net`, covers AFHE-Rec, the accuracy-focused hybrid (family acc), their ablations and the learned baselines; they differ only in
the branches, gate, fusion and training objective they use. The sequence backbone is SASRec (or GRU).
    L semantic    s_L = tau_L cos(W_L h_u, t_i)        text embedding t_i (frozen, PCA-initialised projection fitted on training items)
    M sequential  s_M = tau_M cos(h_u, e_i) * m_i      ID embedding e_i, available only when the item has training evidence (m_i)
    G collab.     s_G = tau_G cos(g_u, g_i) * m_i      LightGCN on the training graph
    gate g(u,i) = floor + (1 - K floor) softmax(MLP[c_ui, sg(s), psi_i, psi_u]);   score = sum_k g_k s_k
Sequence input per item: m_j e_j + text_j (the ID part is masked for items without training evidence).
Thesis version 3 (`train.scheme: staged`, families afhe / acc staged) uses the second code path `Net._v3`: whitened text t, hierarchical content-shrinkage item
representation e_i = mu(t_i) + lam_i delta_i (7.4), three experts with their own scores (7.5), a popularity prior (7.6). Gating, calibration and the prior weight
are applied by `s5_fuse.Fuser` on out-of-fold expert scores (7.8, 7.9)."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .constants import COLLABORATIVE, SEMANTIC, SEQUENTIAL

if hasattr(torch.backends, "mha"):
    torch.backends.mha.set_fastpath_enabled(False)  # 3-D attention masks are not supported by the fused fast path


def _dot(q, E, cand):
    """q [B,d]; E [N+1,d] -> scores [B,N] over all items (cand None) or [B,C] for the candidates."""
    return q @ E[1:].T if cand is None else torch.einsum("bd,bcd->bc", q, E[cand])


def _item(x, cand, B):
    """per-item tensor [N+1, ...] -> [B,N,...] (all items) or [B,C,...] (candidates)."""
    return x[1:][None].expand(B, *x[1:].shape) if cand is None else x[cand]


def pca_basis(x, k, whiten):
    """Top-k principal axes of x [n, D] -> (W [k, D], mean); whiten = unit variance per axis (thesis 7.3: raw sentence embeddings are anisotropic)."""
    mu = x.mean(0)
    xc = x - mu
    ev, V = torch.linalg.eigh(xc.T @ xc / len(x))
    W = V[:, -k:].flip(1).T
    return (W / ev[-k:].flip(0).clamp(min=1e-8).sqrt()[:, None] if whiten else W), mu


def pca_init(lin, x, whiten=False):
    """lin(x) = (x - mean) @ top principal components: keeps the geometry of the frozen text embeddings (fitted on TRAINING items only)."""
    W, mu = pca_basis(x, lin.out_features, whiten)
    with torch.no_grad():
        lin.weight.copy_(W)
        lin.bias.copy_(-(mu @ W.T))


class Prior(nn.Module):
    """Popularity prior b(i) = g(t_i) + psi(log(1 + n_i)) (thesis 7.6). psi is monotone non-decreasing (non-negative weights on a ReLU basis), g lets a
    cold item inherit the popularity typical of its text. content=False gives the count-only prior b(n) (accuracy-track ablation AO20)."""
    def __init__(self, d_t, max_log, content=True, knots=8):
        super().__init__()
        self.g = nn.Linear(d_t, 1) if content else None
        self.register_buffer("c", torch.linspace(0, max(max_log, 1e-3), knots))
        self.w, self.b0 = nn.Parameter(torch.zeros(knots)), nn.Parameter(torch.zeros(1))

    def forward(self, th, n):  # th [N+1, d_t] (ignored without content), n [N+1] training counts -> [N+1]
        b = (F.softplus(self.w - 2) * F.relu(torch.log1p(n)[:, None] - self.c)).sum(1) + self.b0
        return b + self.g(th).squeeze(1) if self.g is not None else b


# ---------------------------------------------------------------- sequence encoders: (x [B,L,d] zeroed at padding, pad [B,L]) -> [B,d]
class SasEnc(nn.Module):
    def __init__(self, d, c, dropout, L):
        super().__init__()
        self.heads, self.pos, self.drop = c.heads, nn.Embedding(L, d), nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d, c.heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, c.layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)

    def forward(self, x, pad):
        L, dev = x.shape[1], x.device
        x = self.drop(x + self.pos(torch.arange(L, device=dev))) * (~pad).unsqueeze(-1)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=dev), 1)[None]
        mask = (causal | pad[:, None, :]) & ~torch.eye(L, dtype=torch.bool, device=dev)  # every row keeps its own position
        return self.enc(x, mask=mask.repeat_interleave(self.heads, 0))[:, -1]


class GruEnc(nn.Module):
    def __init__(self, d, c, dropout, L):
        super().__init__()
        self.gru = nn.GRU(d, d, c.layers, batch_first=True)

    def forward(self, x, pad):
        return self.gru(x)[0][:, -1]


ENCODERS = {"sasrec": SasEnc, "gru": GruEnc}


# ---------------------------------------------------------------- collaborative branch
class Graph(nn.Module):
    """LightGCN on the TRAINING graph: mean of layer outputs; random edge dropout while training; cached in eval mode.
    v3 (thesis 7.5): adjacency D^-1/2 (A + I) D^-1/2 with self-loops, item nodes initialised from the item representation (so isolated items keep their
    content embedding) and a `keep` mask over the edges: the message set of the leak-free edge split (a supervised edge is never in the graph that scores it)."""
    def __init__(self, n_users, n_items, d, layers, edges, v3=False):
        super().__init__()
        self.layers, self._cache, self.v3 = layers, None, v3
        self.U = nn.Embedding(n_users + 1, d)
        self.I = None if v3 else nn.Embedding(n_items + 1, d)
        nn.init.normal_(self.U.weight, std=0.1)
        if self.I is not None:
            nn.init.normal_(self.I.weight, std=0.1)
        self.register_buffer("eu", torch.from_numpy(edges[:, 0]).long())
        self.register_buffer("ei", torch.from_numpy(edges[:, 1]).long())

    def train(self, mode=True):
        self._cache = None
        return super().train(mode)

    def _propagate(self, drop, xi0=None, keep=None):
        eu, ei = self.eu, self.ei
        if keep is not None:
            eu, ei = eu[keep], ei[keep]
        if drop > 0:
            k = torch.rand(len(eu), device=eu.device) >= drop
            eu, ei = eu[k], ei[k]
        loop = 1.0 if self.v3 else 0.0
        du = torch.bincount(eu, minlength=self.U.num_embeddings).float() + loop
        di = torch.bincount(ei, minlength=xi0.shape[0] if self.v3 else self.I.num_embeddings).float() + loop
        du, di = du.clamp(min=1), di.clamp(min=1)
        w = (du[eu] * di[ei]).rsqrt().unsqueeze(1)
        xu, xi = self.U.weight, (xi0 if self.v3 else self.I.weight)
        su, si = [xu], [xi]
        for _ in range(self.layers):
            nu, ni = torch.zeros_like(xu).index_add(0, eu, xi[ei] * w), torch.zeros_like(xi).index_add(0, ei, xu[eu] * w)
            xu, xi = (nu + xu / du.unsqueeze(1), ni + xi / di.unsqueeze(1)) if self.v3 else (nu, ni)
            su.append(xu)
            si.append(xi)
        return torch.stack(su).mean(0), torch.stack(si).mean(0)

    def embeddings(self, drop=0.0, xi0=None, keep=None):
        if self.training:
            return self._propagate(drop, xi0, keep)
        if self._cache is None:
            self._cache = self._propagate(0.0, xi0)
        return self._cache


# ---------------------------------------------------------------- the network
def resolve(cfg):
    """(branches, gate, fusion) actually used: baselines are special cases of the same network (thesis 7.11)."""
    m, f = cfg.model, cfg.family
    if f == "seq":
        return ([SEMANTIC] if m.seq_input == "text" else [SEQUENTIAL]), "equal", "score"
    if f == "lightgcn":
        return [COLLABORATIVE], "equal", "score"
    if f == "concat":
        return [SEMANTIC, SEQUENTIAL, COLLABORATIVE], "equal", "concat"
    return list(m.branches), m.gate, m.fusion  # afhe and acc


class Net(nn.Module):
    def __init__(self, cfg, data):
        super().__init__()
        m, p, d = cfg.model, data.p, cfg.model.d_f
        self.K, self.gate_mode, self.fusion = resolve(cfg)
        K, self.floor, self.text_q, self.concat = self.K, m.weight_floor, bool(m.text_quality), self.fusion == "concat"
        Dt, n = data.T.shape[1], p.n_items
        assert d <= Dt, f"model.d_f={d} must not exceed the text-embedding dimension {Dt}"
        for name, arr in (("T", data.T), ("counts", p.counts), ("ucount", p.ucount), ("q", np.log1p(data.ntok))):
            self.register_buffer(name, torch.from_numpy(np.asarray(arr, dtype=np.float32)))
        self.register_buffer("avail", (self.counts > 0).float())      # item has training evidence (ID / graph usable)
        self.d, self.v3, self.cosine, self.ib = d, cfg.train.scheme == "staged", m.seq_score == "cosine", m.item_bias
        self.expert = self.v3                                         # staged scheme: the net is a bundle of experts, the gate lives in s5_fuse.Fuser
        if self.v3:
            return self._init_v3(cfg, data)
        seq_in = "id_text" if self.concat else (m.seq_input if cfg.family in ("afhe", "proto", "seq") else "id")
        self.needs_seq = self.concat or any(k in K for k in "LM")
        self.use_id_seq = self.needs_seq and seq_in in ("id_text", "id")
        self.use_text_seq = self.needs_seq and seq_in in ("id_text", "text")
        self.P = nn.Linear(Dt, d) if (SEMANTIC in K or self.use_text_seq or self.concat) else None
        if self.P is not None:
            pca_init(self.P, torch.from_numpy(np.asarray(data.T[p.counts > 0], dtype=np.float32)))  # fitted on TRAINING items only
        self.id = nn.Embedding(n + 1, d, padding_idx=0) if (SEQUENTIAL in K or self.use_id_seq or self.concat) else None
        if self.id is not None:
            nn.init.normal_(self.id.weight, std=0.1)
            with torch.no_grad():
                self.id.weight[0].zero_()
        self.enc = ENCODERS[m.encoder](d, m[m.encoder], m.dropout, data.L) if self.needs_seq else None
        self.WL = nn.Linear(d, d, bias=False) if (SEMANTIC in K or self.concat) else None
        edges = np.concatenate([np.stack([np.full(len(tr), u), tr], 1) for u, tr in p.train]).astype(np.int64)
        self.graph = Graph(p.n_users, n, d, m.gcn_layers, edges) if (COLLABORATIVE in K or self.concat) else None
        self.logtau = nn.Parameter(torch.full((len(K),), math.log(10.0)))      # learnable temperature per branch
        self.glog = nn.Parameter(torch.zeros(len(K)))                          # gate 'fixed': global weights
        self.rule = nn.Parameter(torch.tensor([1.0, 0.5]))                     # gate 'rule': g_L = sigmoid(a - b log(1+n_i))
        self.readout = nn.Parameter(torch.full((d,), 10.0))                    # fusion 'representation'
        if self.gate_mode in ("count", "content", "user") and len(K) > 1:
            din = {"count": 5, "content": 5 + len(K) + 2 * m.psi_dim, "user": m.psi_dim + 2}[self.gate_mode]
            self.gate_mlp = nn.Sequential(nn.Linear(din, m.gate_hidden), nn.ReLU(), nn.Linear(m.gate_hidden, len(K)))
            if self.gate_mode in ("content", "user"):
                self.psi_u = nn.Linear(d, m.psi_dim)
            if self.gate_mode == "content":
                self.psi_i = nn.Linear(Dt, m.psi_dim)
        self.cat_op, self.cat_avail = m.concat_op, bool(m.concat_avail)   # fusion-family members F2 (mean instead of concatenation) and F4 (+ availability inputs)
        self.Wa = nn.Linear(d, 2) if self.concat and self.cat_avail else None
        self.bias = nn.Parameter(torch.zeros(n + 1)) if self.ib == "free" else None                   # accuracy track AO20: free per-item bias ...
        self.cprior = Prior(Dt, float(np.log1p(p.counts.max())), content=False) if self.ib == "count" else None   # ... or count-based prior b(n)

    def _init_v3(self, cfg, data):
        m, p, d, Dt, n, K = cfg.model, data.p, cfg.model.d_f, data.T.shape[1], data.p.n_items, self.K
        assert m.d_t <= Dt, f"model.d_t={m.d_t} must not exceed the text-embedding dimension {Dt}"
        self.repr, self.leakfree = m.item_repr, COLLABORATIVE in K and m.graph == "leakfree"
        self.P = nn.Linear(Dt, m.d_t)                                   # whitened PCA projection t_i (7.3), fitted on TRAINING items only
        pca_init(self.P, torch.from_numpy(np.asarray(data.T[p.counts > 0], dtype=np.float32)), m.whiten)
        self.mu = nn.Sequential(nn.Linear(m.d_t, d), nn.ReLU(), nn.Linear(d, d))   # content prediction mu_i of the behavioural embedding
        self.id = nn.Embedding(n + 1, d, padding_idx=0)                 # residual delta_i
        nn.init.normal_(self.id.weight, std=0.1)
        with torch.no_grad():
            self.id.weight[0].zero_()
        self.kap = nn.Parameter(torch.tensor([math.log(math.expm1(m.kappa0)), 0.0]))   # kappa_i = softplus(a + b q_i)
        self.sem = nn.Sequential(nn.Linear(m.d_t, d), nn.ReLU(), nn.Linear(d, m.d_t)) if SEMANTIC in K else None   # light encoder of the history text
        self.enc = ENCODERS[m.encoder](d, m[m.encoder], m.dropout, data.L) if SEQUENTIAL in K else None
        edges = np.concatenate([np.stack([np.full(len(tr), u), tr], 1) for u, tr in p.train]).astype(np.int64)
        self.graph = Graph(p.n_users, n, d, m.gcn_layers, edges, v3=True) if COLLABORATIVE in K else None
        self.logtau = nn.Parameter(torch.full((len(K),), math.log(10.0)))
        self.prior = Prior(m.d_t, float(np.log1p(p.counts.max()))) if m.prior else None

    def _gate(self, users, hist, hu, S, a, cand, B):
        K, C = len(self.K), S[0].shape[1]
        mode = "equal" if (self.gate_mode == "rule" and SEMANTIC not in self.K) else self.gate_mode
        if mode == "equal":
            g = S[0].new_full(tuple(S[0].shape) + (K,), 1.0 / K)
        elif mode == "fixed":
            g = torch.softmax(self.glog, 0).expand(B, C, K)
        elif mode == "user":  # accuracy model: one weight vector per USER (ensemble of the evidences), no item-level or cold-start signal
            f = torch.cat([self.psi_u(hu), torch.log1p((hist > 0).sum(1).float())[:, None], torch.log1p(self.ucount[users])[:, None]], -1)
            g = torch.softmax(self.gate_mlp(f), -1).unsqueeze(1)
        elif mode == "rule":
            n_i = _item(self.counts * a, cand, B)
            gl = torch.sigmoid(self.rule[0] - self.rule[1] * torch.log1p(n_i))
            g = torch.stack([gl if k == SEMANTIC else (1 - gl) / (K - 1) for k in self.K], -1)
        else:
            n_i = _item(self.counts * a, cand, B)              # effective training count (0 when the item is masked)
            c = torch.stack([torch.log1p(n_i), torch.log1p(self.ucount[users])[:, None].expand(B, C),
                             torch.log1p((hist > 0).sum(1).float())[:, None].expand(B, C), 1 - _item(a, cand, B),
                             _item(self.q, cand, B) * (1.0 if self.text_q else 0.0)], -1)    # availability features c_ui
            feats = [c]
            if mode == "content":
                feats += [torch.stack([s.detach() for s in S], -1), _item(self.psi_i(self.T), cand, B), self.psi_u(hu).unsqueeze(1).expand(B, C, -1)]
            g = torch.softmax(self.gate_mlp(torch.cat(feats, -1)), -1)
        return self.floor + (1 - K * self.floor) * g

    def _seq(self, q, E, cand, j):
        """Sequential-expert score: dot product with no unit-norm constraint (the item-vector norm can carry popularity, thesis 7.5) or cosine (AO19)."""
        if self.cosine:
            return self.logtau[j].exp() * _dot(F.normalize(q, dim=-1), F.normalize(E, dim=-1), cand)
        return _dot(q, E, cand) / math.sqrt(self.d)

    def _repr(self, th, n, step):
        """Item representation (thesis 7.4): e = mu + lam delta, lam = n / (n + kappa), delta-dropout in training. r1 `id`: lam delta; r2 `hard`: delta if n >= 1 else mu."""
        mu, delta = self.mu(th), self.id.weight
        if step is not None and getattr(step, "p_delta", 0) > 0:
            delta = delta * (torch.rand(len(delta), 1, device=delta.device) >= step.p_delta).float()
        lam = n / (n + F.softplus(self.kap[0] + self.kap[1] * self.q)) if self.repr == "shrinkage" else (n > 0).float()
        e = lam[:, None] * delta if self.repr == "id" else torch.where(lam[:, None] > 0, delta, mu) if self.repr == "hard" else mu + lam[:, None] * delta
        return e, lam, mu

    def _v3(self, users, hist, cand, step):
        """Experts S, Q, C (thesis 7.5) on the shrinkage item representation. Returns the equal-weight mean of the standardised expert scores (stage-1 model
        selection only) and parts with the raw expert scores, the prior logits b, the counts and lambda the fuser needs."""
        K = self.K
        a = self.avail if step is None or step.cold is None else self.avail * (1 - step.cold)     # random input masking (ablation G6)
        n = self.counts * a
        th = self.P(self.T)
        e, lam, mu = self._repr(th, n, step)
        pad, S, hu = hist == 0, [], None
        for j, k in enumerate(K):
            if k == SEMANTIC:
                m = (~pad).float().unsqueeze(-1)
                ps = F.normalize(self.sem((th[hist] * m).sum(1) / m.sum(1).clamp(min=1)), dim=-1)
                S.append(self.logtau[j].exp() * _dot(ps, F.normalize(th, dim=-1), cand))
            elif k == SEQUENTIAL:
                hu = self.enc(e[hist] * (~pad).unsqueeze(-1), pad)
                S.append(self._seq(hu, e, cand, j))
            else:
                gu, gi = self.graph.embeddings(step.edge_dropout if step is not None else 0.0, e, None if step is None else step.keep)
                S.append(_dot(gu[users], gi, cand) / math.sqrt(self.d))
        z = torch.stack([(s - s.mean(-1, keepdim=True)) / s.std(-1, keepdim=True).clamp(min=1e-6) for s in S], -1)
        parts = {"S": S, "g": None, "hu": hu, "b": self.prior(th, n) if self.prior is not None else None, "cnt": n, "lam": lam, "mu": mu, "e": e, "ucnt": self.ucount[users]}
        return z.mean(-1), parts

    def delta_penalty(self):
        """Mean squared residual of the warm items: the Gaussian prior around the content prediction (7.4)."""
        return (self.id.weight[1:].pow(2).sum(1) * self.avail[1:]).sum() / self.avail.sum().clamp(min=1)

    def distill_loss(self, parts):
        """Optional distillation: pull mu_i toward the stop-gradient representation of items with n >= 5 (7.4)."""
        sel = self.counts >= 5
        return F.mse_loss(parts["mu"][sel], parts["e"].detach()[sel]) if sel.any() else 0.0

    def forward(self, users, hist, cand=None, step=None):
        if self.v3:
            return self._v3(users, hist, cand, step)
        score, parts = self._legacy(users, hist, cand, step)
        B = users.shape[0]
        if self.bias is not None:
            score = score + _item(self.bias, cand, B)
        if self.cprior is not None:
            score = score + _item(self.cprior(None, self.counts), cand, B)
        return score, parts

    def _legacy(self, users, hist, cand, step):
        """-> (scores [B,C] or [B,N], parts). `step` (training only) carries the simulated-cold item mask, history-mask rate, edge dropout."""
        B = users.shape[0]
        a = self.avail if step is None or step.cold is None else self.avail * (1 - step.cold)
        tt = self.P(self.T) if self.P is not None else None
        pad, hu = hist == 0, None
        if self.enc is not None:
            x = 0
            if self.use_id_seq:
                hm = a[hist]
                if step is not None and step.p_hist > 0:
                    hm = hm * (torch.rand_like(hm) >= step.p_hist).float()
                x = x + self.id(hist) * hm.unsqueeze(-1)
            if self.use_text_seq:
                x = x + tt[hist]
            hu = self.enc(x * (~pad).unsqueeze(-1), pad)
        gu = gi = None
        if self.graph is not None:
            gu, gi = self.graph.embeddings(step.edge_dropout if step is not None else 0.0)
        if self.concat:  # baseline: concatenate [text | sequence | graph] on both sides, one dot product
            uq, it = [self.WL(hu), hu, gu[users]], [tt, self.id.weight * a[:, None], gi * a[:, None]]
            s = _dot(torch.cat(uq, -1), torch.cat(it, -1), cand) if self.cat_op == "cat" else _dot(sum(uq) / 3, sum(it) / 3, cand)
            if self.Wa is not None:  # F4: availability flags and log-counts as extra inputs, no gate
                s = s + (self.Wa(hu)[:, None, :] * _item(torch.stack([torch.log1p(self.counts), a], -1), cand, B)).sum(-1)
            return s, None
        br = []
        for k in self.K:
            if k == SEMANTIC:
                br.append((F.normalize(self.WL(hu), dim=-1), F.normalize(tt, dim=-1), None))
            elif k == SEQUENTIAL:
                br.append((F.normalize(hu, dim=-1), F.normalize(self.id.weight, dim=-1), a) if self.cosine else (hu / math.sqrt(self.d), self.id.weight, a))
            else:
                br.append((F.normalize(gu[users], dim=-1), F.normalize(gi, dim=-1), a))
        tau, S = self.logtau.exp(), []
        for j, (q, E, mk) in enumerate(br):
            s = tau[j] * _dot(q, E, cand)
            S.append(s if mk is None else s * _item(mk, cand, B))
        if len(S) == 1:
            return S[0], {"S": S, "g": None}
        g = self._gate(users, hist, hu, S, a, cand, B)
        if self.fusion == "representation":  # gate over branch interaction vectors, one learned read-out
            z = 0
            for j, (q, E, mk) in enumerate(br):
                v = q[:, None, :] * (E[1:][None].expand(B, -1, -1) if cand is None else E[cand])
                z = z + g[..., j:j + 1] * (v if mk is None else v * _item(mk, cand, B).unsqueeze(-1))
            return (z * self.readout).sum(-1), {"S": S, "g": g}
        return (g * torch.stack(S, -1)).sum(-1), {"S": S, "g": g}


class Popularity(nn.Module):
    """Non-trained baseline: items ranked by training count."""
    def __init__(self, counts):
        super().__init__()
        self.register_buffer("c", torch.log1p(torch.from_numpy(np.asarray(counts, dtype=np.float32))))

    def forward(self, users, hist, cand=None, step=None):
        return _item(self.c, cand, users.shape[0]), None


class SemKnn(nn.Module):
    """Training-free semantic kNN (thesis 7.12): cosine of the mean history text embedding with every item text; no ID evidence, no training."""
    def __init__(self, T):
        super().__init__()
        self.register_buffer("T", F.normalize(torch.from_numpy(np.asarray(T, dtype=np.float32)), dim=-1))

    def forward(self, users, hist, cand=None, step=None):
        m = (hist > 0).float().unsqueeze(-1)
        return _dot(F.normalize((self.T[hist] * m).sum(1), dim=-1), self.T, cand), None


class PriorOnly(nn.Module):
    """The content-predicted popularity prior b alone (thesis 7.12 baseline; also the item vector of the "+P" views in stage 6)."""
    def __init__(self, cfg, data):
        super().__init__()
        self.register_buffer("T", torch.from_numpy(np.asarray(data.T, dtype=np.float32)))
        self.register_buffer("counts", torch.from_numpy(np.asarray(data.p.counts, dtype=np.float32)))
        self.P = nn.Linear(self.T.shape[1], cfg.model.d_t)
        pca_init(self.P, self.T[self.counts > 0], cfg.model.whiten)
        self.prior = Prior(cfg.model.d_t, float(np.log1p(data.p.counts.max())))

    def b(self):
        return self.prior(self.P(self.T), self.counts)       # [N+1]

    def forward(self, users, hist, cand=None, step=None):
        return _item(self.b(), cand, users.shape[0]), None


class Adjust(nn.Module):
    """A baseline with one additive item term (stage 6 views, thesis 7.12): score = z(s) + w x, s standardised per user over the items, x an item vector.
    "+P" x = standardised log content-predicted prior, "+C" x = cold-item indicator (the single offset of the calibration baseline), "+B" x = -log(1 + n)
    standardised (the count penalty of the boosting baseline). w is tuned on validation by the same rule as gamma (7.10), so a gain of the proposed model
    is not credited to the prior."""
    def __init__(self, model, x):
        super().__init__()
        self.model, self.w = model, 0.0
        self.register_buffer("x", x)

    def decomp(self, users, hist):
        s, _ = self.model(users, hist, None)
        s0 = (s - s.mean(-1, keepdim=True)) / s.std(-1, keepdim=True).clamp(min=1e-6)
        return s0, self.x[1:].expand_as(s0)

    def set_w(self, w):
        self.w = w

    def forward(self, users, hist, cand=None, step=None):
        s0, x = self.decomp(users, hist)
        return s0 + self.w * x, None


BIN_EDGES = (1, 2, 3, 4, 5, 6, 11, 21, 51)   # count bins n = 0, 1, 2, 3, 4, 5, 6-10, 11-20, 21-50, >50 (thesis 7.18b); also the bins of the reliability tables


def bin_of(n):
    return torch.bucketize(n, torch.tensor(BIN_EDGES, device=n.device, dtype=n.dtype), right=True)


class Fuser(nn.Module):
    """Stage 2 of thesis 7.9: gate, calibration and prior weight over FROZEN experts (7.7, 7.8). Inputs are the `parts` of Net._v3:
        A(i)    = {S, Q} + ({C} if n_i >= 1)                     availability; the softmax runs over A(i) only (Proposition 2), fuse.renorm false = G1
        r(u,i)  = [log(1+n_i), log(1+n_u), log(1+L_u), 1[n_i=0], q_i, lam_i, max-cos(t_i, history), rho_k(bin_i)]   rho = out-of-fold reliability tables
        s~_k    = alpha_k(r) s_k + beta_k(r)                     calibration (alpha > 0), fuse.calib false = G8
        s       = gamma b(i) + sum_{k in A(i)} g_k s~_k          gate g = softmax(MLP[r, sg(s~), psi_i, psi_u]);  gamma is set in stage 6 (operating point)
    model.gate: content | count (counts only, G2) | user (one weight vector per user, F6 / accuracy track) | rule (G3) | fixed (G4) | equal | stack (F13) | rrf (F14).
    Features come from fixed whitened text (not from the net), so a gate trained on fold experts transfers to the final experts."""
    def __init__(self, cfg, data):
        super().__init__()
        m, f, p = cfg.model, cfg.fuse, data.p
        self.K, self.mode, self.renorm, self.calib, self.eps, self.rel = list(m.branches), m.gate, f.renorm, f.calib, m.weight_floor, f.reliability
        K, psi = len(self.K), m.psi_dim
        T = torch.from_numpy(np.asarray(data.T, dtype=np.float32))
        W, mu = pca_basis(T[torch.from_numpy(p.counts > 0)], m.d_t, True)
        Tw = (T - mu) @ W.T
        Tw[0] = 0
        self.register_buffer("Tw", Tw)
        self.register_buffer("Twn", F.normalize(Tw, dim=-1))
        self.register_buffer("q", torch.log1p(torch.from_numpy(np.asarray(data.ntok, dtype=np.float32))))
        dr = 7 + K
        din = {"content": dr + K + 2 * psi, "count": 4, "user": psi + 2, "stack": dr + K}.get(m.gate)
        if din:
            self.mlp = nn.Sequential(nn.Linear(din, m.gate_hidden), nn.ReLU(), nn.Linear(m.gate_hidden, 1 if m.gate == "stack" else K))
        self.wpi, self.wpu = nn.Linear(m.d_t, psi), nn.Linear(m.d_t, psi)
        self.glog, self.rule = nn.Parameter(torch.zeros(K)), nn.Parameter(torch.tensor([1.0, 0.5]))
        self.cal = nn.Linear(dr, 2 * K)
        nn.init.zeros_(self.cal.weight)
        with torch.no_grad():
            self.cal.bias.copy_(torch.cat([torch.full((K,), 0.5413), torch.zeros(K)]))   # softplus(0.5413) = 1: start from the identity
        self.rho = nn.Parameter(torch.zeros(len(BIN_EDGES) + 1, K), requires_grad=False)       # filled from out-of-fold scores before the gate is trained
        self.gamma = nn.Parameter(torch.tensor(float(f.gamma_train)), requires_grad=False)     # prior strength, set by the operating-point rule (7.10)

    def _maxcos(self, hist, cand):
        th = self.Twn[hist]
        c = torch.einsum("bld,nd->bln", th, self.Twn[1:]) if cand is None else torch.einsum("bld,bcd->blc", th, self.Twn[cand])
        return c.masked_fill((hist == 0)[:, :, None], -1.0).max(1).values

    def forward(self, parts, hist, cand=None):
        """-> (s0 [B,C], x [B,C] = log prior, g [B,C,K] or None); fused score = s0 + gamma x."""
        S, B, K = parts["S"], hist.shape[0], len(self.K)
        it = lambda v: _item(v, cand, B)
        n, lam = it(parts["cnt"]), it(parts["lam"])
        avail = (n > 0).float()
        ones = lambda: torch.ones_like(n)
        nu, Lu = [torch.log1p(v.float())[:, None].expand_as(n) for v in (parts["ucnt"], (hist > 0).sum(1))]
        r = torch.cat([torch.stack([torch.log1p(n), nu, Lu, 1 - avail, it(self.q), lam, self._maxcos(hist, cand)], -1), self.rho[bin_of(n)] * float(self.rel)], -1)
        St = torch.stack(S, -1)
        A = torch.stack([avail if k == COLLABORATIVE else ones() for k in self.K], -1) if self.mode != "user" else torch.ones_like(St)
        Ab = A > 0 if self.renorm else torch.ones_like(A, dtype=torch.bool)
        o = self.cal(r) if self.calib else None
        Sc = F.softplus(o[..., :K]) * St + o[..., K:] if self.calib else St
        Sc = Sc if self.renorm else Sc * A                   # G1: an unavailable expert contributes a zero score and keeps its weight (Proposition 2)
        g = None
        if self.mode == "stack":
            s0 = self.mlp(torch.cat([r, St * A], -1)).squeeze(-1)
        elif self.mode == "rrf":                              # reciprocal rank fusion over the available experts (training-free)
            s0 = sum(A[..., j] / (60.0 + St[..., j].argsort(1, descending=True).argsort(1) + 1) for j in range(K))
        else:
            if self.mode in ("content", "count", "user"):
                m_ = (hist > 0).float().unsqueeze(-1)
                pu = self.wpu((self.Tw[hist] * m_).sum(1) / m_.sum(1).clamp(min=1))
                if self.mode == "user":
                    logit = self.mlp(torch.cat([pu, nu[:, :1], Lu[:, :1]], -1)).unsqueeze(1)
                else:
                    logit = self.mlp(torch.cat([r, Sc.detach(), it(self.wpi(self.Tw)), pu[:, None, :].expand(-1, n.shape[1], -1)], -1) if self.mode == "content" else r[..., :4])
            elif self.mode == "fixed":
                logit = self.glog.expand_as(St)
            else:
                logit = torch.zeros_like(St)
            if self.mode == "rule" and SEMANTIC in self.K:
                one = F.one_hot(torch.tensor(self.K.index(SEMANTIC), device=n.device), K).to(n)
                gs = torch.sigmoid(self.rule[0] - self.rule[1] * torch.log1p(n))[..., None]
                oth = Ab.float() * (1 - one)
                g = one * gs + (1 - one) * oth / oth.sum(-1, keepdim=True).clamp(min=1) * (1 - gs)
            else:
                g = torch.softmax(logit if self.mode == "user" else logit.masked_fill(~Ab, float("-inf")), -1)
            if self.eps > 0:                                  # weight floor over the available experts
                nA = Ab.float().sum(-1, keepdim=True)
                g = Ab.float() * self.eps + (1 - self.eps * nA) * g
            s0 = (g * Sc).sum(-1)
        b = parts["b"]
        x = it(F.pad(F.log_softmax(b[1:], 0), (1, 0))) if b is not None else torch.zeros_like(s0)
        return s0, x, g


class Fused(nn.Module):
    """The staged model at inference (thesis 7.11): frozen experts `net` + `fuser`; score = s0 + gamma x. `decomp` lets stage 6 score a whole gamma grid in one pass."""
    def __init__(self, net, fuser):
        super().__init__()
        self.net, self.fuser, self.K = net, fuser, net.K

    def decomp(self, users, hist):
        _, parts = self.net(users, hist, None)
        s0, x, _ = self.fuser(parts, hist)
        return s0, x

    def set_w(self, w):
        self.fuser.gamma.data.fill_(w)

    def forward(self, users, hist, cand=None, step=None):
        _, parts = self.net(users, hist, cand, step)
        s0, x, g = self.fuser(parts, hist, cand)
        return s0 + self.fuser.gamma * x, {"S": parts["S"], "g": g}


def build_model(cfg, data, bare=False):
    """bare=True: the expert net alone (stage 1 trains it); otherwise the complete model, for the staged scheme Fused(experts, fuser)."""
    if cfg.family in ("afhe", "acc") and cfg.train.scheme == "staged" and not bare:
        return Fused(Net(cfg, data), Fuser(cfg, data))
    if cfg.family == "popularity":
        return Popularity(data.p.counts)
    if cfg.family == "knn":
        return SemKnn(data.T)
    if cfg.family == "prior":
        return PriorOnly(cfg, data)
    return Net(cfg, data)
