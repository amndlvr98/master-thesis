"""Shared building blocks of the networks: score helpers, PCA projection of the frozen text embeddings, popularity prior, sequence encoders, LightGCN graph."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if hasattr(torch.backends, "mha"):
    torch.backends.mha.set_fastpath_enabled(False)  # 3-D attention masks are not supported by the fused fast path


def dot_scores(q, E, cand):
    """q [B,d]; E [N+1,d] -> scores [B,N] over all items (cand None) or [B,C] for the candidates."""
    return q @ E[1:].T if cand is None else torch.einsum("bd,bcd->bc", q, E[cand])


def per_item(x, cand, B):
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
    content_init (thesis 7.5): adjacency D^-1/2 (A + I) D^-1/2 with self-loops, item nodes initialised from the item representation (so isolated items keep their
    content embedding) and a `keep` mask over the edges: the message set of the leak-free edge split (a supervised edge is never in the graph that scores it)."""
    def __init__(self, n_users, n_items, d, layers, edges, content_init=False):
        super().__init__()
        self.layers, self._cache, self.content_init = layers, None, content_init
        self.U = nn.Embedding(n_users + 1, d)
        self.I = None if content_init else nn.Embedding(n_items + 1, d)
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
        loop = 1.0 if self.content_init else 0.0
        du = torch.bincount(eu, minlength=self.U.num_embeddings).float() + loop
        di = torch.bincount(ei, minlength=xi0.shape[0] if self.content_init else self.I.num_embeddings).float() + loop
        du, di = du.clamp(min=1), di.clamp(min=1)
        w = (du[eu] * di[ei]).rsqrt().unsqueeze(1)
        xu, xi = self.U.weight, (xi0 if self.content_init else self.I.weight)
        su, si = [xu], [xi]
        for _ in range(self.layers):
            nu, ni = torch.zeros_like(xu).index_add(0, eu, xi[ei] * w), torch.zeros_like(xi).index_add(0, ei, xu[eu] * w)
            xu, xi = (nu + xu / du.unsqueeze(1), ni + xi / di.unsqueeze(1)) if self.content_init else (nu, ni)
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


class EvidenceTables(nn.Module):
    """The frozen per-item and per-user tables every network reads: text embedding T, training counts, user history counts, text length q (log tokens)
    and availability (the item has training evidence, so its ID embedding and graph neighbourhood are usable). `cosine`: sequential-expert scoring mode."""
    def __init__(self, data, d, cosine):
        super().__init__()
        for name, arr in (("T", data.T), ("counts", data.p.counts), ("ucount", data.p.ucount), ("q", np.log1p(data.ntok))):
            self.register_buffer(name, torch.from_numpy(np.asarray(arr, dtype=np.float32)))
        self.register_buffer("avail", (self.counts > 0).float())
        self.d, self.cosine = d, cosine
