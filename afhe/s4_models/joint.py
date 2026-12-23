"""STAGE 4  MODELS  -  JointNet (thesis 7.11 baselines, the preliminary gated prototype and the accuracy track)."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..constants import COLLABORATIVE, SEMANTIC, SEQUENTIAL
from .blocks import ENCODERS, EvidenceTables, Graph, Prior, dot_scores, pca_init, per_item


def resolve(cfg):
    """(branches, gate, fusion) actually used: baselines are special cases of the same network (thesis 7.11)."""
    m, f = cfg.model, cfg.family
    if f == "seq":
        return ([SEMANTIC] if m.seq_input == "text" else [SEQUENTIAL]), "equal", "score"
    if f == "lightgcn":
        return [COLLABORATIVE], "equal", "score"
    if f == "concat":
        return list(m.branches), "equal", "concat"                     # F0 uses all three experts; F1 / D8 name a subset in model.branches
    return list(m.branches), m.gate, m.fusion  # afhe and acc


class JointNet(EvidenceTables):
    """One network, one loss (train.scheme: joint): the learned baselines (SASRec, GRU4Rec, LightGCN, content-only, concatenation fusion F0/F2/F4), the gated
    prototype (family proto) and the accuracy-track models (family acc). Branches, gate and fusion are chosen by the family (`resolve`).
    L semantic    s_L = tau_L cos(W_L h_u, t_i)        text embedding t_i (frozen, PCA-initialised projection fitted on training items)
    M sequential  s_M = tau_M cos(h_u, e_i) * m_i      ID embedding e_i, available only when the item has training evidence (m_i)   (dot product: model.seq_score)
    G collab.     s_G = tau_G cos(g_u, g_i) * m_i      LightGCN on the training graph
    gate g(u,i) = floor + (1 - K floor) softmax(MLP[c_ui, sg(s), psi_i, psi_u]);   score = sum_k g_k s_k
    Sequence input per item: m_j e_j + text_j (the ID part is masked for items without training evidence)."""
    staged = False

    def __init__(self, cfg, data):
        m, p, d = cfg.model, data.p, cfg.model.d_f
        super().__init__(data, d, m.seq_score == "cosine")
        self.K, self.gate_mode, self.fusion = resolve(cfg)
        K, self.floor, self.text_q, self.concat = self.K, m.weight_floor, bool(m.text_quality), self.fusion == "concat"
        Dt, n = data.T.shape[1], p.n_items
        assert d <= Dt, f"model.d_f={d} must not exceed the text-embedding dimension {Dt}"
        self.ib = m.item_bias
        seq_in = "id_text" if self.concat else (m.seq_input if cfg.family in ("afhe", "proto", "seq") or "model.seq_input" in cfg["pinned"] else "id")   # acc: text only in the S expert unless pinned (AO25)
        self.needs_seq = self.concat or any(k in K for k in (SEMANTIC, SEQUENTIAL))
        self.use_id_seq = self.needs_seq and seq_in in ("id_text", "id")
        self.use_text_seq = self.needs_seq and seq_in in ("id_text", "text")
        self.P = nn.Linear(Dt, d) if (SEMANTIC in K or self.use_text_seq or self.concat) else None
        if self.P is not None:
            pca_init(self.P, torch.from_numpy(np.asarray(data.T[p.counts > 0], dtype=np.float32)), m.whiten)  # fitted on TRAINING items only (AO26: whitening on / off)
        self.id = nn.Embedding(n + 1, d, padding_idx=0) if (SEQUENTIAL in K or self.use_id_seq or self.concat) else None
        if self.id is not None:
            nn.init.normal_(self.id.weight, std=0.1)
            with torch.no_grad():
                self.id.weight[0].zero_()
        self.enc = ENCODERS[m.encoder](d, m[m.encoder], m.dropout, data.L) if self.needs_seq else None
        self.WL = nn.Linear(d, d, bias=False) if SEMANTIC in K else None
        edges = np.concatenate([np.stack([np.full(len(tr), u), tr], 1) for u, tr in p.train]).astype(np.int64)
        self.graph = Graph(p.n_users, n, d, m.gcn_layers, edges) if COLLABORATIVE in K else None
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
        self.stop_grad = bool(m.stop_grad_experts)                        # AO11: the gate trains on frozen copies of the expert scores
        self.cat_op, self.cat_avail, self.expert_dropout = m.concat_op, bool(m.concat_avail), m.expert_dropout   # fusion family: F2 mean, F4 + availability inputs, F9 expert dropout
        self.Wa = nn.Linear(d, 2) if self.concat and self.cat_avail else None
        self.bias = nn.Parameter(torch.zeros(n + 1)) if self.ib == "free" else None                   # accuracy track AO20: free per-item bias ...
        self.cprior = Prior(Dt, float(np.log1p(p.counts.max())), content=False) if self.ib == "count" else None   # ... or count-based prior b(n)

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
            n_i = per_item(self.counts * a, cand, B)
            gl = torch.sigmoid(self.rule[0] - self.rule[1] * torch.log1p(n_i))
            g = torch.stack([gl if k == SEMANTIC else (1 - gl) / (K - 1) for k in self.K], -1)
        else:
            n_i = per_item(self.counts * a, cand, B)              # effective training count (0 when the item is masked)
            c = torch.stack([torch.log1p(n_i), torch.log1p(self.ucount[users])[:, None].expand(B, C),
                             torch.log1p((hist > 0).sum(1).float())[:, None].expand(B, C), 1 - per_item(a, cand, B),
                             per_item(self.q, cand, B) * (1.0 if self.text_q else 0.0)], -1)    # availability features c_ui
            feats = [c]
            if mode == "content":
                feats += [torch.stack([s.detach() for s in S], -1), per_item(self.psi_i(self.T), cand, B), self.psi_u(hu).unsqueeze(1).expand(B, C, -1)]
            g = torch.softmax(self.gate_mlp(torch.cat(feats, -1)), -1)
        g = self.floor + (1 - K * self.floor) * g
        if self.training and self.expert_dropout > 0 and K > 1:            # AO16: one random expert may be dropped per example; the weights are renormalised
            keep = (torch.rand(B, 1, K, device=g.device) >= self.expert_dropout).float()
            keep.scatter_(2, torch.randint(K, (B, 1, 1), device=g.device), 1.0)
            g = g * keep
            g = g / g.sum(-1, keepdim=True)
        return g

    def forward(self, users, hist, cand=None, step=None):
        score, parts = self._fused_score(users, hist, cand, step)
        B = users.shape[0]
        if self.bias is not None:
            score = score + per_item(self.bias, cand, B)
        if self.cprior is not None:
            score = score + per_item(self.cprior(None, self.counts), cand, B)
        return score, parts

    def _fused_score(self, users, hist, cand, step):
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
            side = {SEMANTIC: lambda: (self.WL(hu), tt), SEQUENTIAL: lambda: (hu, self.id.weight * a[:, None]), COLLABORATIVE: lambda: (gu[users], gi * a[:, None])}
            pairs = [side[k]() for k in self.K]
            if self.training and self.expert_dropout > 0:     # F9: a whole expert disappears from both sides for this step; at least one stays
                keep = torch.rand(len(pairs)) >= self.expert_dropout
                keep[torch.randint(len(pairs), (1,))] = True
                pairs = [(u * float(k), i * float(k)) for (u, i), k in zip(pairs, keep)]
            uq, it = [u for u, _ in pairs], [i for _, i in pairs]
            s = dot_scores(torch.cat(uq, -1), torch.cat(it, -1), cand) if self.cat_op == "cat" else dot_scores(sum(uq) / len(uq), sum(it) / len(it), cand)
            if self.Wa is not None:  # F4: availability flags and log-counts as extra inputs, no gate
                s = s + (self.Wa(hu)[:, None, :] * per_item(torch.stack([torch.log1p(self.counts), a], -1), cand, B)).sum(-1)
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
            s = tau[j] * dot_scores(q, E, cand)
            S.append(s if mk is None else s * per_item(mk, cand, B))
        if len(S) == 1:
            return S[0], {"S": S, "g": None}
        g = self._gate(users, hist, hu, S, a, cand, B)
        if self.fusion == "representation":  # gate over branch interaction vectors, one learned read-out
            z = 0
            for j, (q, E, mk) in enumerate(br):
                v = q[:, None, :] * (E[1:][None].expand(B, -1, -1) if cand is None else E[cand])
                z = z + g[..., j:j + 1] * (v if mk is None else v * per_item(mk, cand, B).unsqueeze(-1))
            return (z * self.readout).sum(-1), {"S": S, "g": g}
        if self.fusion == "probability":     # AO12: mixture in probability space p = sum_k g_k softmax(s_k), returned as log p
            return torch.log((g * torch.stack([torch.softmax(s, 1) for s in S], -1)).sum(-1) + 1e-9), {"S": S, "g": g}
        return (g * torch.stack([s.detach() for s in S] if self.stop_grad else S, -1)).sum(-1), {"S": S, "g": g}
