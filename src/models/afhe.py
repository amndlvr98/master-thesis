"""AFHE-Rec: candidate-level adaptive fusion of semantic (z_L), sequential (z_M), collaborative (z_G) evidence.
fuse(b) -> (scores [B,C], gate weights [B,C,3] = [g_L, g_M, g_G]); score(b) = fuse(b)[0].
Config (model.*): fusion adaptive|fixed (fixed = learned GLOBAL weights), use [L,M,G] subset, pair_term (adds
z_M*z_L to the scorer input, since z_M(u) and z_L(i) are independent), sem_in_seq (add semantic emb to history items)."""
import os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from src.data.text import load_sem
from .lightgcn import LightGCN
from .mamba import MambaEncoder


def pca_init(lin, x):
    """Init lin so that lin(x) = (x - mean) @ top-k principal components."""
    mu = x.mean(0)
    xc = x - mu
    _, V = torch.linalg.eigh(xc.T @ xc / len(x))
    W = V[:, -lin.out_features:].flip(1).T
    with torch.no_grad():
        lin.weight.copy_(W)
        lin.bias.copy_(-(mu @ W.T))


class AFHE(nn.Module):
    def __init__(self, sp, cfg):
        super().__init__()
        m = cfg["model"]
        d, df = m["emb_dim"], m["d_f"]
        self.fusion, self.pair_term, self.scale = m["fusion"], m["pair_term"], df ** 0.5
        self.gate_feats, self.force_cold = m.get("gate_feats", True), False  # ablation / analysis switches
        self.use = ["L" in m["use"], "M" in m["use"], "G" in m["use"]]
        sem = torch.from_numpy(load_sem(cfg))
        assert sem.shape[0] == sp["n_items"] + 1, (f"semantic embeddings have {sem.shape[0]} rows but the data has {sp['n_items'] + 1} (item set changed): "
                                                  "re-run  python -m src.data.embed")
        counts = torch.tensor(sp["counts"]).float()
        nu = np.zeros(sp["n_users"] + 1)
        for u, tr in sp["train"]:
            nu[u] = len(tr)
        for name, t in (("sem", sem), ("counts", counts), ("ucount", torch.tensor(nu).float()),
                        ("off", ~torch.tensor(self.use))):
            self.register_buffer(name, t, persistent=False)
        self.L_max = cfg["data"]["max_seq_len"]
        self.item = nn.Embedding(sp["n_items"] + 1, d, padding_idx=0)
        nn.init.normal_(self.item.weight, std=0.02)
        with torch.no_grad():
            self.item.weight[0].zero_()
        self.hist_proj = nn.Linear(sem.shape[1], d, bias=False) if m["sem_in_seq"] else None
        self.drop, self.enc, self.gcn = nn.Dropout(m["dropout"]), MambaEncoder(cfg), LightGCN(sp, cfg)
        self.P_L, self.P_M, self.P_G = nn.Linear(sem.shape[1], df), nn.Linear(d, df), nn.Linear(d, df, bias=False)
        pca_init(self.P_L, sem[counts > 0])
        self.gate = nn.Sequential(nn.Linear(3 * df + 4, m["gate_hidden"]), nn.ReLU(), nn.Linear(m["gate_hidden"], 3))
        self.glog = nn.Parameter(torch.zeros(3))  # global weights for fusion=fixed
        self.head = nn.Sequential(nn.Linear(df * (2 if self.pair_term else 1), 2 * df), nn.ReLU(),
                                  nn.Dropout(m["dropout"]), nn.Linear(2 * df, 1))

    def n(self, t):  # unit-normalize (x sqrt(d_f) for O(1) element scale); zero vectors stay zero
        return F.normalize(t.float(), dim=-1) * self.scale

    def fuse(self, b):
        hist, cand, u = b["hist"], b["cand"], b["u"]
        x = self.item(hist)
        if self.hist_proj is not None:
            x = x + self.hist_proj(self.sem[hist])
        zM = self.P_M(self.enc(self.drop(x)))                    # [B, df]
        zL = self.n(self.P_L(self.sem)[cand])                    # [B, C, df]
        if self.use[2]:
            zg, av = self.gcn.pair(u, cand, drop=True)
            zG = self.n(self.P_G(zg))
        else:
            zG, av = torch.zeros_like(zL), (self.counts[cand] > 0).float()
        if self.force_cold:  # analysis: hide all graph evidence
            zG, av = zG * 0, av * 0
        zM = self.n(zM)[:, None].expand_as(zL)
        n_i = self.counts[cand] * av
        c = torch.stack([torch.log1p(n_i), torch.log1p(self.ucount[u])[:, None].expand_as(n_i),
                         ((hist > 0).sum(1).float() / self.L_max)[:, None].expand_as(n_i), 1 - av], -1)
        c = c if self.gate_feats else c * 0
        if self.fusion == "adaptive":
            logits = self.gate(torch.cat([zL, zM, zG, c], -1))
        elif self.fusion == "equal":
            logits = torch.zeros(*cand.shape, 3, device=cand.device)
        else:
            logits = self.glog.expand(*cand.shape, 3)
        g = logits.float().masked_fill(self.off, -1e9).softmax(-1)
        zF = g[..., 0:1] * zL + g[..., 1:2] * zM + g[..., 2:3] * zG
        h = torch.cat([zF, zM * zL], -1) if self.pair_term else zF
        return self.head(h).squeeze(-1), g

    def score(self, b):
        return self.fuse(b)[0]
