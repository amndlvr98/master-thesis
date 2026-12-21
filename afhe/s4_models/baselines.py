"""STAGE 4  MODELS  -  non-learned and prior-only baselines (thesis 7.12)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .blocks import Prior, dot_scores, pca_init, per_item


class Popularity(nn.Module):
    """Non-trained baseline: items ranked by training count."""
    def __init__(self, counts):
        super().__init__()
        self.register_buffer("c", torch.log1p(torch.from_numpy(np.asarray(counts, dtype=np.float32))))

    def forward(self, users, hist, cand=None, step=None):
        return per_item(self.c, cand, users.shape[0]), None


class SemKnn(nn.Module):
    """Training-free semantic kNN (thesis 7.12): cosine of the mean history text embedding with every item text; no ID evidence, no training."""
    def __init__(self, T):
        super().__init__()
        self.register_buffer("T", F.normalize(torch.from_numpy(np.asarray(T, dtype=np.float32)), dim=-1))

    def forward(self, users, hist, cand=None, step=None):
        m = (hist > 0).float().unsqueeze(-1)
        return dot_scores(F.normalize((self.T[hist] * m).sum(1), dim=-1), self.T, cand), None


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
        return per_item(self.b(), cand, users.shape[0]), None
