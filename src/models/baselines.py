"""Non-trained baselines: score_fn(batch) -> [B, C]. popularity / content (PLM-embedding profile of the history) / random."""
import os, numpy as np, torch
import torch.nn.functional as F
from src.data.text import load_sem


def popularity(sp, cfg, dev):
    c, g = torch.tensor(sp["counts"], dtype=torch.float32, device=dev), torch.Generator().manual_seed(cfg["seed"])
    return lambda b: c[b["cand"]] + 1e-3 * torch.rand(b["cand"].shape, generator=g).to(dev)  # noise breaks ties


def content(sp, cfg, dev):
    raw = load_sem(cfg)
    assert raw.shape[0] == sp["n_items"] + 1, f"embeddings ({raw.shape[0]} rows) do not match the data ({sp['n_items'] + 1} items): re-run python -m src.data.embed"
    sem = F.normalize(torch.from_numpy(raw).to(dev), dim=-1)

    def f(b):
        prof = F.normalize(sem[b["hist"]].sum(1), dim=-1)      # pad rows are zero
        return (prof[:, None] * sem[b["cand"]]).sum(-1)
    return f


def random_(sp, cfg, dev):
    g = torch.Generator().manual_seed(cfg["seed"])
    return lambda b: torch.rand(b["cand"].shape, generator=g).to(dev)


BASELINES = {"popularity": popularity, "content": content, "random": random_}
