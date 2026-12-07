"""STAGE 4  MODELS  (thesis 7.3-7.8, 7.11)
One network, `Net`, covers AFHE-Rec, its ablations and the learned baselines; they differ only in the branches, gate and fusion they use.
    L semantic    s_L = tau_L cos(W_L h_u, t_i)        text embedding t_i (frozen, PCA-initialised projection fitted on training items)
    M sequential  s_M = tau_M cos(h_u, e_i) * m_i      ID embedding e_i, available only when the item has training evidence (m_i)
    G collab.     s_G = tau_G cos(g_u, g_i) * m_i      LightGCN on the training graph
    gate g(u,i) = floor + (1 - K floor) softmax(MLP[c_ui, sg(s), psi_i, psi_u]);   score = sum_k g_k s_k
Sequence input per item: m_j e_j + text_j (the ID part is masked for items without training evidence)."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if hasattr(torch.backends, "mha"):
    torch.backends.mha.set_fastpath_enabled(False)  # 3-D attention masks are not supported by the fused fast path


def _dot(q, E, cand):
    """q [B,d]; E [N+1,d] -> scores [B,N] over all items (cand None) or [B,C] for the candidates."""
    return q @ E[1:].T if cand is None else torch.einsum("bd,bcd->bc", q, E[cand])


def _item(x, cand, B):
    """per-item tensor [N+1, ...] -> [B,N,...] (all items) or [B,C,...] (candidates)."""
    return x[1:][None].expand(B, *x[1:].shape) if cand is None else x[cand]


def pca_init(lin, x):
    """lin(x) = (x - mean) @ top principal components: keeps the geometry of the frozen text embeddings."""
    mu = x.mean(0)
    xc = x - mu
    _, V = torch.linalg.eigh(xc.T @ xc / len(x))
    W = V[:, -lin.out_features:].flip(1).T
    with torch.no_grad():
        lin.weight.copy_(W)
        lin.bias.copy_(-(mu @ W.T))


# ---------------------------------------------------------------- sequence encoders: (x [B,L,d] zeroed at padding, pad [B,L]) -> [B,d]
class MambaMixer(nn.Module):
    """Selective state-space block in pure PyTorch (sequential scan, one fused op per step)."""
    def __init__(self, d, c):
        super().__init__()
        self.di, self.ds, self.dt_rank = c.expand * d, c.d_state, math.ceil(d / 16)
        self.in_proj = nn.Linear(d, 2 * self.di, bias=False)
        self.conv = nn.Conv1d(self.di, self.di, c.d_conv, groups=self.di, padding=c.d_conv - 1, bias=False)
        self.x_proj = nn.Linear(self.di, self.dt_rank + 2 * self.ds, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.di)
        self.out_proj = nn.Linear(self.di, d, bias=False)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, self.ds + 1).float()).repeat(self.di, 1))
        self.D = nn.Parameter(torch.ones(self.di))
        dt = torch.exp(torch.rand(self.di) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3)).clamp(min=1e-4)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, x):
        B, L, _ = x.shape
        x, z = self.in_proj(x).chunk(2, -1)
        x = F.silu(self.conv(x.transpose(1, 2))[..., :L].transpose(1, 2))
        dt, Bm, Cm = self.x_proj(x).split([self.dt_rank, self.ds, self.ds], -1)
        dt = F.softplus(self.dt_proj(dt))
        dA = torch.exp(dt.unsqueeze(-1) * -torch.exp(self.A_log))
        dBx = dt.unsqueeze(-1) * Bm.unsqueeze(2) * x.unsqueeze(-1)
        h, hs = x.new_zeros(B, self.di, self.ds), []
        for t in range(L):
            h = torch.addcmul(dBx[:, t], dA[:, t], h)  # dA_t * h + dBx_t
            hs.append(h)
        y = (torch.stack(hs, 1) * Cm.unsqueeze(2)).sum(-1) + x * self.D
        return self.out_proj(y * F.silu(z))


class MambaEnc(nn.Module):
    def __init__(self, d, c, dropout, L):
        super().__init__()
        self.ln = nn.ModuleList(nn.LayerNorm(d) for _ in range(c.layers))
        self.mix = nn.ModuleList(MambaMixer(d, c) for _ in range(c.layers))
        self.norm, self.drop = nn.LayerNorm(d), nn.Dropout(dropout)

    def forward(self, x, pad):
        keep = (~pad).unsqueeze(-1)
        for ln, mix in zip(self.ln, self.mix):
            x = x + self.drop(mix(ln(x) * keep))  # padding stays inert
        return self.norm(x)[:, -1]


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


ENCODERS = {"mamba": ("mamba", MambaEnc), "sasrec": ("sasrec", SasEnc), "gru": ("gru", GruEnc)}


# ---------------------------------------------------------------- collaborative branch
class Graph(nn.Module):
    """LightGCN on the TRAINING graph: mean of layer outputs; random edge dropout while training; cached in eval mode."""
    def __init__(self, n_users, n_items, d, layers, edges):
        super().__init__()
        self.layers, self._cache = layers, None
        self.U, self.I = nn.Embedding(n_users + 1, d), nn.Embedding(n_items + 1, d)
        nn.init.normal_(self.U.weight, std=0.1)
        nn.init.normal_(self.I.weight, std=0.1)
        self.register_buffer("eu", torch.from_numpy(edges[:, 0]).long())
        self.register_buffer("ei", torch.from_numpy(edges[:, 1]).long())

    def train(self, mode=True):
        self._cache = None
        return super().train(mode)

    def _propagate(self, drop):
        eu, ei = self.eu, self.ei
        if drop > 0:
            keep = torch.rand(len(eu), device=eu.device) >= drop
            eu, ei = eu[keep], ei[keep]
        du = torch.bincount(eu, minlength=self.U.num_embeddings).float().clamp(min=1)
        di = torch.bincount(ei, minlength=self.I.num_embeddings).float().clamp(min=1)
        w = (du[eu] * di[ei]).rsqrt().unsqueeze(1)
        xu, xi = self.U.weight, self.I.weight
        su, si = [xu], [xi]
        for _ in range(self.layers):
            xu, xi = torch.zeros_like(xu).index_add(0, eu, xi[ei] * w), torch.zeros_like(xi).index_add(0, ei, xu[eu] * w)
            su.append(xu)
            si.append(xi)
        return torch.stack(su).mean(0), torch.stack(si).mean(0)

    def embeddings(self, drop=0.0):
        if self.training:
            return self._propagate(drop)
        if self._cache is None:
            self._cache = self._propagate(0.0)
        return self._cache


# ---------------------------------------------------------------- the network
def resolve(cfg):
    """(branches, gate, fusion) actually used: baselines are special cases of the same network (thesis 7.11)."""
    m, f = cfg.model, cfg.family
    if f == "seq":
        return (["L"] if m.seq_input == "text" else ["M"]), "equal", "score"
    if f == "lightgcn":
        return ["G"], "equal", "score"
    if f == "concat":
        return ["L", "M", "G"], "equal", "concat"
    return list(m.branches), m.gate, m.fusion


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
        seq_in = "id_text" if self.concat else (m.seq_input if cfg.family in ("afhe", "seq") else "id")
        self.needs_seq = self.concat or any(k in K for k in "LM")
        self.use_id_seq = self.needs_seq and seq_in in ("id_text", "id")
        self.use_text_seq = self.needs_seq and seq_in in ("id_text", "text")
        self.P = nn.Linear(Dt, d) if ("L" in K or self.use_text_seq or self.concat) else None
        if self.P is not None:
            pca_init(self.P, torch.from_numpy(np.asarray(data.T[p.counts > 0], dtype=np.float32)))  # fitted on TRAINING items only
        self.id = nn.Embedding(n + 1, d, padding_idx=0) if ("M" in K or self.use_id_seq or self.concat) else None
        if self.id is not None:
            nn.init.normal_(self.id.weight, std=0.1)
            with torch.no_grad():
                self.id.weight[0].zero_()
        key, cls = ENCODERS[m.encoder]
        self.enc = cls(d, m[key], m.dropout, data.L) if self.needs_seq else None
        self.WL = nn.Linear(d, d, bias=False) if ("L" in K or self.concat) else None
        edges = np.concatenate([np.stack([np.full(len(tr), u), tr], 1) for u, tr in p.train]).astype(np.int64)
        self.graph = Graph(p.n_users, n, d, m.gcn_layers, edges) if ("G" in K or self.concat) else None
        self.logtau = nn.Parameter(torch.full((len(K),), math.log(10.0)))      # learnable temperature per branch
        self.glog = nn.Parameter(torch.zeros(len(K)))                          # gate 'fixed': global weights
        self.rule = nn.Parameter(torch.tensor([1.0, 0.5]))                     # gate 'rule': g_L = sigmoid(a - b log(1+n_i))
        self.readout = nn.Parameter(torch.full((d,), 10.0))                    # fusion 'representation'
        if self.gate_mode in ("count", "content") and len(K) > 1:
            din = 5 + (len(K) + 2 * m.psi_dim if self.gate_mode == "content" else 0)
            self.gate_mlp = nn.Sequential(nn.Linear(din, m.gate_hidden), nn.ReLU(), nn.Linear(m.gate_hidden, len(K)))
            if self.gate_mode == "content":
                self.psi_i, self.psi_u = nn.Linear(Dt, m.psi_dim), nn.Linear(d, m.psi_dim)

    def _gate(self, users, hist, hu, S, a, cand, B):
        K, C = len(self.K), S[0].shape[1]
        n_i = _item(self.counts * a, cand, B)                  # effective training count (0 when the item is masked)
        mode = "equal" if (self.gate_mode == "rule" and "L" not in self.K) else self.gate_mode
        if mode == "equal":
            g = S[0].new_full(tuple(S[0].shape) + (K,), 1.0 / K)
        elif mode == "fixed":
            g = torch.softmax(self.glog, 0).expand(B, C, K)
        elif mode == "rule":
            gl = torch.sigmoid(self.rule[0] - self.rule[1] * torch.log1p(n_i))
            g = torch.stack([gl if k == "L" else (1 - gl) / (K - 1) for k in self.K], -1)
        else:
            c = torch.stack([torch.log1p(n_i), torch.log1p(self.ucount[users])[:, None].expand(B, C),
                             torch.log1p((hist > 0).sum(1).float())[:, None].expand(B, C), 1 - _item(a, cand, B),
                             _item(self.q, cand, B) * (1.0 if self.text_q else 0.0)], -1)    # availability features c_ui
            feats = [c]
            if mode == "content":
                feats += [torch.stack([s.detach() for s in S], -1), _item(self.psi_i(self.T), cand, B), self.psi_u(hu).unsqueeze(1).expand(B, C, -1)]
            g = torch.softmax(self.gate_mlp(torch.cat(feats, -1)), -1)
        return self.floor + (1 - K * self.floor) * g

    def forward(self, users, hist, cand=None, step=None):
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
            return _dot(torch.cat([self.WL(hu), hu, gu[users]], -1), torch.cat([tt, self.id.weight * a[:, None], gi * a[:, None]], -1), cand), None
        br = []
        for k in self.K:
            if k == "L":
                br.append((F.normalize(self.WL(hu), dim=-1), F.normalize(tt, dim=-1), None))
            elif k == "M":
                br.append((F.normalize(hu, dim=-1), F.normalize(self.id.weight, dim=-1), a))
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


def build_model(cfg, data):
    return Popularity(data.p.counts) if cfg.family == "popularity" else Net(cfg, data)
