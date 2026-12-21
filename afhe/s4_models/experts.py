"""STAGE 4  MODELS  -  ExpertNet (thesis 7.3-7.6): whitened text, shrinkage item representation, experts S / Q / C, popularity prior."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..constants import COLLABORATIVE, SEMANTIC, SEQUENTIAL
from .blocks import ENCODERS, EvidenceTables, Graph, Prior, dot_scores, pca_init


class ExpertNet(EvidenceTables):
    """Stage 1 of thesis 7.9 (train.scheme: staged; family afhe and acc staged): a bundle of the experts S, Q, C and the popularity prior on the hierarchical
    content-shrinkage item representation e_i = mu(t_i) + lam_i delta_i (7.4). Every expert has its own score and loss; gating, calibration and the prior weight
    are applied by `fusion.Fuser` on out-of-fold expert scores (7.8). `forward` returns the equal-weight mean of the standardised expert scores (stage-1 model
    selection only) and `parts` with the raw expert scores, prior logits, counts and lambda."""
    staged = True

    def __init__(self, cfg, data):
        m, p, d, Dt, n = cfg.model, data.p, cfg.model.d_f, data.T.shape[1], data.p.n_items
        super().__init__(data, d, m.seq_score == "cosine")
        self.K = K = list(m.branches)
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
        self.kappa_text, self.cold_history = m.kappa_text, m.cold_history              # R3: one kappa for all items | R5: treatment of cold items inside histories
        self.unk = nn.Parameter(torch.randn(d) * 0.1) if m.cold_history == "unknown" else None
        self.sem = nn.Sequential(nn.Linear(m.d_t, d), nn.ReLU(), nn.Linear(d, m.d_t)) if SEMANTIC in K else None   # light encoder of the history text
        self.enc = ENCODERS[m.encoder](d, m[m.encoder], m.dropout, data.L) if SEQUENTIAL in K else None
        edges = np.concatenate([np.stack([np.full(len(tr), u), tr], 1) for u, tr in p.train]).astype(np.int64)
        self.graph = Graph(p.n_users, n, d, m.gcn_layers, edges, content_init=True) if COLLABORATIVE in K else None
        self.logtau = nn.Parameter(torch.full((len(K),), math.log(10.0)))
        self.prior = Prior(m.d_t, float(np.log1p(p.counts.max())), content=m.prior_content) if m.prior else None

    def _seq(self, q, E, cand, j):
        """Sequential-expert score: dot product with no unit-norm constraint (the item-vector norm can carry popularity, thesis 7.5) or cosine (AO19)."""
        if self.cosine:
            return self.logtau[j].exp() * dot_scores(F.normalize(q, dim=-1), F.normalize(E, dim=-1), cand)
        return dot_scores(q, E, cand) / math.sqrt(self.d)

    def _repr(self, th, n, step):
        """Item representation (thesis 7.4): e = mu + lam delta, lam = n / (n + kappa), delta-dropout in training. r1 `id`: lam delta; r2 `hard`: delta if n >= 1 else mu."""
        mu, delta = self.mu(th), self.id.weight
        if step is not None and getattr(step, "p_delta", 0) > 0:
            delta = delta * (torch.rand(len(delta), 1, device=delta.device) >= step.p_delta).float()
        lam = n / (n + F.softplus(self.kap[0] + (self.kap[1] * self.q if self.kappa_text else 0.0))) if self.repr == "shrinkage" else (n > 0).float()
        e = lam[:, None] * delta if self.repr == "id" else torch.where(lam[:, None] > 0, delta, mu) if self.repr == "hard" else mu + lam[:, None] * delta
        return e, lam, mu

    def _history_vectors(self, e, n, hist, pad):
        """Input of the sequence encoder (R5): a cold item inside a history is its content embedding (default: e = mu because lambda = 0), a zero vector, or one learned token."""
        x, warm = e[hist], (n[hist] > 0).unsqueeze(-1)
        if self.cold_history == "drop":
            x = x * warm
        elif self.cold_history == "unknown":
            x = torch.where(warm, x, self.unk.expand_as(x))
        return x * (~pad).unsqueeze(-1)

    def forward(self, users, hist, cand=None, step=None):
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
                S.append(self.logtau[j].exp() * dot_scores(ps, F.normalize(th, dim=-1), cand))
            elif k == SEQUENTIAL:
                hu = self.enc(self._history_vectors(e, n, hist, pad), pad)
                S.append(self._seq(hu, e, cand, j))
            else:
                gu, gi = self.graph.embeddings(step.edge_dropout if step is not None else 0.0, e, None if step is None else step.keep)
                S.append(dot_scores(gu[users], gi, cand) / math.sqrt(self.d))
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
