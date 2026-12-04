"""Pure-PyTorch Mamba (selective SSM, sequential scan; no CUDA kernels needed) + ID-only baseline.
Left-padded inputs are inert: zero embedding -> zero x -> state stays 0 (no biases on that path)."""
import math, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class MambaMixer(nn.Module):
    def __init__(self, d, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.di, self.ds, self.dt_rank = expand * d, d_state, math.ceil(d / 16)
        self.in_proj = nn.Linear(d, 2 * self.di, bias=False)
        self.conv = nn.Conv1d(self.di, self.di, d_conv, groups=self.di, padding=d_conv - 1, bias=False)
        self.x_proj = nn.Linear(self.di, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.di)
        self.out_proj = nn.Linear(self.di, d, bias=False)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1).float()).repeat(self.di, 1))
        self.D = nn.Parameter(torch.ones(self.di))
        dt = torch.exp(torch.rand(self.di) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3)).clamp(min=1e-4)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, x):  # always fp32: the scan is precision-sensitive under AMP
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self._fwd(x.float())

    def _fwd(self, x):  # [B, L, d] -> [B, L, d]
        B, L, _ = x.shape
        x, z = self.in_proj(x).chunk(2, -1)
        x = F.silu(self.conv(x.transpose(1, 2))[..., :L].transpose(1, 2))  # causal depthwise conv
        dt, Bm, Cm = self.x_proj(x).split([self.dt_rank, self.ds, self.ds], -1)
        dt = F.softplus(self.dt_proj(dt))                       # [B, L, di]
        dA = torch.exp(dt.unsqueeze(-1) * -torch.exp(self.A_log))  # [B, L, di, ds]
        dBx = dt.unsqueeze(-1) * Bm.unsqueeze(2) * x.unsqueeze(-1)
        h, ys = x.new_zeros(B, self.di, self.ds), []
        for t in range(L):
            h = dA[:, t] * h + dBx[:, t]
            ys.append((h * Cm[:, t].unsqueeze(1)).sum(-1))
        y = torch.stack(ys, 1) + x * self.D
        return self.out_proj(y * F.silu(z))


class Block(nn.Module):
    def __init__(self, d, drop, **kw):
        super().__init__()
        self.norm, self.mix, self.drop = nn.LayerNorm(d), MambaMixer(d, **kw), nn.Dropout(drop)

    def forward(self, x):
        return x + self.drop(self.mix(self.norm(x)))


class MambaEncoder(nn.Module):
    """Embedded history [B, L, d] (left-padded) -> user vector [B, d] (last position)."""
    def __init__(self, cfg):
        super().__init__()
        m = cfg["model"]
        d = m["emb_dim"]
        self.blocks = nn.ModuleList(Block(d, m["dropout"], d_state=m["d_state"], d_conv=m["d_conv"],
                                          expand=m["expand"]) for _ in range(m["mamba_layers"]))
        self.norm = nn.LayerNorm(d)
        self.ckpt = cfg.get("hw", {}).get("grad_ckpt", False)  # recompute activations to save GPU memory

    def forward(self, x):
        for b in self.blocks:
            x = checkpoint(b, x, use_reentrant=False) if (self.ckpt and self.training and torch.is_grad_enabled()) else b(x)
        return self.norm(x)[:, -1]


class MambaRec(nn.Module):
    """ID-only Mamba4Rec-style baseline. score(batch) -> [B, C]."""
    def __init__(self, n_items, cfg):
        super().__init__()
        d = cfg["model"]["emb_dim"]
        self.item = nn.Embedding(n_items + 1, d, padding_idx=0)
        nn.init.normal_(self.item.weight, std=0.02)
        with torch.no_grad():
            self.item.weight[0].zero_()
        self.drop, self.enc = nn.Dropout(cfg["model"]["dropout"]), MambaEncoder(cfg)

    def encode(self, hist):
        return self.enc(self.drop(self.item(hist)))

    def score(self, b):
        return (self.encode(b["hist"])[:, None] * self.item(b["cand"])).sum(-1)
