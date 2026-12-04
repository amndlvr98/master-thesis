"""LightGCN on the TRAIN user-item graph. pair(u, cand) -> z_G(u,i) = e_u * e_i  and an availability flag.
Cold items (no train edges) get z_G = 0. Training-time item-level collaborative dropout simulates cold items
(masked items -> z_G = 0, avail = 0). Also usable as a CF baseline: build("lightgcn")."""
import numpy as np, torch, torch.nn as nn


class LightGCN(nn.Module):
    def __init__(self, sp, cfg):
        super().__init__()
        m = cfg["model"]
        self.nu, self.ni, self.L, self.p = sp["n_users"] + 1, sp["n_items"] + 1, m["gcn_layers"], m["collab_dropout"]
        lens = [len(tr) for _, tr in sp["train"]]
        us = np.repeat([u for u, _ in sp["train"]], lens)
        its = np.concatenate([tr for _, tr in sp["train"]])
        e = np.unique(np.stack([us, its], 1), axis=0)
        u, i = torch.tensor(e[:, 0]), torch.tensor(e[:, 1])
        du, di = torch.bincount(u, minlength=self.nu).float(), torch.bincount(i, minlength=self.ni).float()
        w = (du[u] * di[i]).rsqrt()
        idx = torch.stack([torch.cat([u, self.nu + i]), torch.cat([self.nu + i, u])])
        N = self.nu + self.ni
        self.register_buffer("adj", torch.sparse_coo_tensor(idx, torch.cat([w, w]), (N, N)).coalesce(), persistent=False)
        self.register_buffer("warm", torch.tensor(sp["counts"] > 0).float(), persistent=False)
        self.emb = nn.Embedding(N, m["emb_dim"])
        nn.init.normal_(self.emb.weight, std=0.1)
        self._cache = None

    def train(self, mode=True):
        self._cache = None
        return super().train(mode)

    def propagate(self):
        with torch.autocast(device_type=self.emb.weight.device.type, enabled=False):  # sparse mm in fp32
            x = self.emb.weight
            outs = [x]
            for _ in range(self.L):
                x = torch.sparse.mm(self.adj, x)
                outs.append(x)
            out = torch.stack(outs).mean(0)
        return out[:self.nu], out[self.nu:] * self.warm[:, None]

    def embeddings(self):
        if self.training:
            return self.propagate()
        if self._cache is None:
            self._cache = self.propagate()
        return self._cache

    def pair(self, u, cand, drop=False):
        """u [B], cand [B, C] -> z_G [B, C, d], avail [B, C] (1 = graph evidence present)."""
        eu, ei = self.embeddings()
        av = self.warm[cand]
        if drop and self.training and self.p > 0:
            av = av * (torch.rand(ei.shape[0], device=ei.device) >= self.p).float()[cand]
        return eu[u][:, None] * ei[cand] * av.unsqueeze(-1), av

    def score(self, b):  # CF baseline
        return self.pair(b["u"], b["cand"])[0].sum(-1)
