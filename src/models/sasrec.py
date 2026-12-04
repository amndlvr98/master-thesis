"""SASRec baseline. score(batch) -> [B, C] dot-product scores of encoded history vs candidate item embeddings."""
import torch, torch.nn as nn

if hasattr(torch.backends, "mha"):  # 3D attn masks are not supported by the fused fast path
    torch.backends.mha.set_fastpath_enabled(False)


class SASRec(nn.Module):
    def __init__(self, n_items, cfg):
        super().__init__()
        m, L = cfg["model"], cfg["data"]["max_seq_len"]
        d, self.heads = m["emb_dim"], m["heads"]
        self.item, self.pos = nn.Embedding(n_items + 1, d, padding_idx=0), nn.Embedding(L, d)
        for e in (self.item, self.pos):
            nn.init.normal_(e.weight, std=0.02)
        with torch.no_grad():
            self.item.weight[0].zero_()
        layer = nn.TransformerEncoderLayer(d, self.heads, 2 * d, m["dropout"], batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, m["sas_layers"], norm=nn.LayerNorm(d), enable_nested_tensor=False)
        self.drop = nn.Dropout(m["dropout"])

    def encode(self, hist):  # hist [B, L], left-padded with 0 -> [B, d]
        B, L = hist.shape
        pad, dev = hist == 0, hist.device
        x = self.drop(self.item(hist) + self.pos(torch.arange(L, device=dev))) * (~pad).unsqueeze(-1)
        eye = torch.eye(L, dtype=torch.bool, device=dev)
        mask = (torch.triu(torch.ones(L, L, dtype=torch.bool, device=dev), 1)[None] | pad[:, None, :]) & ~eye
        return self.enc(x, mask=mask.repeat_interleave(self.heads, 0))[:, -1]

    def score(self, b):  # b: hist [B, L], cand [B, C]
        return (self.encode(b["hist"])[:, None] * self.item(b["cand"])).sum(-1)
