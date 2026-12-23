"""STAGE 4  MODELS  -  cold-start and long-tail baselines (thesis 7.12).
SIMPLIFIED RE-IMPLEMENTATIONS inside this framework (same data, encoder, full-softmax loss, tuning budget), NOT reproductions of the published systems:
  ColdGenNet   `coldgen`   ALDI / Heater style: a generator maps item text to the behavioural ID embedding, trained by distillation on warm items; items without training
               evidence use the generated vector.
  TailCtxNet   `tailctx`   CITIES style: the embedding of a tail item (fewer than `model.tail_threshold` interactions) is inferred from the contexts it appears in (the mean ID
               embedding of its neighbours in the training sequences); the inference network is trained to reproduce the embeddings of the well-observed items.
  AdaptorNet   `unisrec`   UniSRec style: item vectors from frozen text through a whitening projection and a mixture-of-experts adaptor; `model.unisrec_id` adds an ID embedding
               (transductive setting).
All three feed SASRec / GRU and score with a dot product like the `sasrec` baseline."""
import math
import numpy as np
import torch
import torch.nn as nn
from .blocks import ENCODERS, EvidenceTables, dot_scores, pca_init


class _ItemSeqNet(EvidenceTables):
    """A sequence model whose item vectors come from `item_vectors(a)`: score = <h_u, e_i> / sqrt(d). a [N+1] = availability (training evidence, minus simulated cold)."""
    def __init__(self, cfg, data):
        m = cfg.model
        super().__init__(data, m.d_f, False)
        self.enc = ENCODERS[m.encoder](m.d_f, m[m.encoder], m.dropout, data.L)

    def item_vectors(self, a):
        raise NotImplementedError

    def forward(self, users, hist, cand=None, step=None):
        a = self.avail if step is None or step.cold is None else self.avail * (1 - step.cold)
        e, aux = self.item_vectors(a)
        pad = hist == 0
        hu = self.enc(e[hist] * (~pad).unsqueeze(-1), pad)
        return dot_scores(hu, e, cand) / math.sqrt(self.d), {"g": None, "S": None, "aux": aux}


def _id_table(n, d):
    emb = nn.Embedding(n + 1, d, padding_idx=0)
    nn.init.normal_(emb.weight, std=0.1)
    with torch.no_grad():
        emb.weight[0].zero_()
    return emb


class ColdGenNet(_ItemSeqNet):
    def __init__(self, cfg, data):
        super().__init__(cfg, data)
        d, n = cfg.model.d_f, data.p.n_items
        self.id = _id_table(n, d)
        self.P = nn.Linear(data.T.shape[1], d)
        pca_init(self.P, torch.from_numpy(np.asarray(data.T[data.p.counts > 0], dtype=np.float32)))
        self.gen = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))

    def item_vectors(self, a):
        gen = self.gen(self.P(self.T))
        warm = (a > 0).float()[:, None]
        distill = ((gen - self.id.weight.detach()) ** 2).sum(1)
        return warm * self.id.weight + (1 - warm) * gen, (distill * self.avail).sum() / self.avail.sum().clamp(min=1)


class TailCtxNet(_ItemSeqNet):
    def __init__(self, cfg, data):
        super().__init__(cfg, data)
        d, n = cfg.model.d_f, data.p.n_items
        self.id, self.thr = _id_table(n, d), cfg.model.tail_threshold
        pairs = [np.stack([tr[:-1], tr[1:]], 1) for _, tr in data.p.train if len(tr) > 1]
        co = np.concatenate(pairs + [p[:, ::-1] for p in pairs]).astype(np.int64)         # neighbours in both directions
        self.register_buffer("co_i", torch.from_numpy(co[:, 0]))
        self.register_buffer("co_j", torch.from_numpy(co[:, 1]))
        self.register_buffer("deg", torch.bincount(self.co_i, minlength=n + 1).float().clamp(min=1))
        self.gen = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))

    def item_vectors(self, a):
        w = self.id.weight
        ctx = torch.zeros_like(w).index_add(0, self.co_i, w[self.co_j].detach()) / self.deg[:, None]
        gen = self.gen(ctx)
        head = ((self.counts * a) >= self.thr).float()[:, None]
        distill = (((gen - w.detach()) ** 2).sum(1) * head[:, 0]).sum() / head.sum().clamp(min=1)
        return head * w + (1 - head) * gen, distill


class AdaptorNet(_ItemSeqNet):
    def __init__(self, cfg, data):
        super().__init__(cfg, data)
        m, d, n = cfg.model, cfg.model.d_f, data.p.n_items
        self.P = nn.Linear(data.T.shape[1], d)
        pca_init(self.P, torch.from_numpy(np.asarray(data.T[data.p.counts > 0], dtype=np.float32)), m.whiten)
        self.experts = nn.ModuleList([nn.Linear(d, d) for _ in range(m.n_adaptors)])
        self.router = nn.Linear(data.T.shape[1], m.n_adaptors)
        self.id = _id_table(n, d) if m.unisrec_id else None

    def item_vectors(self, a):
        z = self.P(self.T)
        mix = torch.softmax(self.router(self.T), -1)
        e = (mix.unsqueeze(-1) * torch.stack([f(z) for f in self.experts], 1)).sum(1)
        return (e + a[:, None] * self.id.weight if self.id is not None else e), None
