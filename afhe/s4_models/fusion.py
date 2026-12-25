"""STAGE 4  MODELS  -  stage 2 of thesis 7.9: gate / calibration (Fuser), the staged model at inference (Fused), baseline views (Adjust)."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..constants import COLLABORATIVE, SEMANTIC
from .blocks import pca_basis, per_item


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


_EDGES = {}     # the bin boundaries as a tensor per (device, dtype): built once, not for every batch


def bin_of(n):
    key = (n.device, n.dtype)
    if key not in _EDGES:
        _EDGES[key] = torch.tensor(BIN_EDGES, device=n.device, dtype=n.dtype)
    return torch.bucketize(n.contiguous(), _EDGES[key], right=True)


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
        din = {"content": dr + K + 2 * psi, "hard": dr + K + 2 * psi, "count": 4, "user": psi + 2, "stack": dr + K}.get(m.gate)
        if din:
            self.mlp = nn.Sequential(nn.Linear(din, m.gate_hidden), nn.ReLU(), nn.Linear(m.gate_hidden, 1 if m.gate == "stack" else K))
        self.wpi, self.wpu = nn.Linear(m.d_t, psi), nn.Linear(m.d_t, psi)
        self.state_summary = f.user_summary == "state"
        self.wps = nn.Linear(m.d_f, psi)                                  # psi_u = W h_u from the sequence state (thesis 7.8); wpu = from the history text (fuse.user_summary: text)
        self.glog, self.rule = nn.Parameter(torch.zeros(K)), nn.Parameter(torch.tensor([1.0, 0.5]))
        self.cal = nn.Linear(dr, 2 * K)
        nn.init.zeros_(self.cal.weight)
        mask = torch.ones(dr)
        if not f.count_features:                                           # AO9: a content-aware gate without any count, availability-strength or reliability feature
            mask[[0, 3, 5]], mask[7:] = 0, 0
        self.register_buffer("feature_mask", mask)
        self.train_prior = f.train_prior
        self.pw, self.pv = nn.Parameter(torch.tensor(math.log(math.expm1(1.0)))), nn.Linear(dr, 1)   # prior weights (thesis 7.9): b' = softplus(pw) b + v.r, identity at the start
        nn.init.zeros_(self.pv.weight)
        nn.init.zeros_(self.pv.bias)
        with torch.no_grad():
            self.cal.bias.copy_(torch.cat([torch.full((K,), 0.5413), torch.zeros(K)]))   # softplus(0.5413) = 1: start from the identity
        self.rho = nn.Parameter(torch.zeros(len(BIN_EDGES) + 1, K), requires_grad=False)       # filled from out-of-fold scores before the gate is trained
        self.gamma = nn.Parameter(torch.tensor(float(f.gamma_train)), requires_grad=False)     # prior strength, set by the operating-point rule (7.10)

    def _maxcos(self, hist, cand):
        th = self.Twn[hist]
        c = torch.einsum("bld,nd->bln", th, self.Twn[1:]) if cand is None else torch.einsum("bld,bcd->blc", th, self.Twn[cand])
        return c.masked_fill((hist == 0)[:, :, None], -1.0).max(1).values

    def forward(self, parts, hist, cand=None, drop=None):
        """-> (s0 [B,C], x [B,C] = log prior, g [B,C,K] or None); fused score = s0 + gamma x. drop = index of an expert to knock out: it is treated as unavailable
        for every item and the gate renormalises over the others (knock-out faithfulness, thesis 7.18)."""
        S, B, K = parts["S"], hist.shape[0], len(self.K)
        it = lambda v: per_item(v, cand, B)
        n, lam = it(parts["cnt"]), it(parts["lam"])
        avail = (n > 0).float()
        ones = lambda: torch.ones_like(n)
        nu, Lu = [torch.log1p(v.float())[:, None].expand_as(n) for v in (parts["ucnt"], (hist > 0).sum(1))]
        r = torch.cat([torch.stack([torch.log1p(n), nu, Lu, 1 - avail, it(self.q), lam, self._maxcos(hist, cand)], -1), self.rho[bin_of(n)] * float(self.rel)], -1) * self.feature_mask
        St = torch.stack(S, -1)
        A = torch.stack([avail if k == COLLABORATIVE else ones() for k in self.K], -1) if self.mode != "user" else torch.ones_like(St)
        if drop is not None:
            A = A * (1 - F.one_hot(torch.tensor(drop, device=n.device), K).to(A))
        Ab = A > 0 if self.renorm else torch.ones_like(A, dtype=torch.bool)
        o = self.cal(r) if self.calib else None
        Sc = F.softplus(o[..., :K]) * St + o[..., K:] if self.calib else St
        Sc = Sc if self.renorm else Sc * A                   # G1: an unavailable expert contributes a zero score and keeps its weight (Proposition 2)
        g = None
        if self.mode == "stack":
            s0 = self.mlp(torch.cat([r, St * A], -1)).squeeze(-1)
        elif self.mode == "poe":                              # F12: product of experts = sum of the calibrated per-expert log-probabilities over the available experts
            s0 = (A * F.log_softmax(Sc.masked_fill(A == 0, float("-inf")), 1).nan_to_num(0.0)).sum(-1)
        elif self.mode == "rrf":                              # reciprocal rank fusion over the available experts (training-free)
            s0 = sum(A[..., j] / (60.0 + St[..., j].argsort(1, descending=True).argsort(1) + 1) for j in range(K))
        else:
            if self.mode in ("content", "hard", "count", "user"):
                m_ = (hist > 0).float().unsqueeze(-1)
                pu = self.wps(parts["hu"]) if self.state_summary and parts.get("hu") is not None else self.wpu((self.Tw[hist] * m_).sum(1) / m_.sum(1).clamp(min=1))
                if self.mode == "user":
                    logit = self.mlp(torch.cat([pu, nu[:, :1], Lu[:, :1]], -1)).unsqueeze(1)
                else:
                    logit = self.mlp(torch.cat([r, Sc.detach(), it(self.wpi(self.Tw)), pu[:, None, :].expand(-1, n.shape[1], -1)], -1) if self.mode in ("content", "hard") else r[..., :4])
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
                g = torch.softmax(logit if self.mode == "user" else logit.masked_fill(~Ab, float("-inf")), -1).nan_to_num(0.0)   # no available expert: weight 0, the prior alone ranks the item
            if self.mode == "hard":                           # F15: hard routing, one expert per pair (straight-through gradient)
                g = F.one_hot(g.argmax(-1), K).to(g) + g - g.detach()
            if self.eps > 0:                                  # weight floor over the available experts
                nA = Ab.float().sum(-1, keepdim=True)
                g = Ab.float() * self.eps + (1 - self.eps * nA) * g
            s0 = (g * Sc).sum(-1)
        b = parts["b"]
        x = it(F.pad(F.log_softmax(b[1:], 0), (1, 0))) if b is not None else torch.zeros_like(s0)
        if b is not None and self.train_prior:
            x = F.softplus(self.pw) * x + self.pv(r).squeeze(-1)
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

    @torch.no_grad()
    def knockout(self, users, hist, k):
        """The fused score without expert k (index into `K`)."""
        _, parts = self.net(users, hist, None)
        s0, x, _ = self.fuser(parts, hist, None, drop=k)
        return s0 + self.fuser.gamma * x

    def forward(self, users, hist, cand=None, step=None):
        _, parts = self.net(users, hist, cand, step)
        s0, x, g = self.fuser(parts, hist, cand)
        return s0 + self.fuser.gamma * x, {"S": parts["S"], "g": g, "cnt": parts["cnt"]}
