"""Frozen PLM item embeddings -> data/proc/sem_emb.npy, shape [n_items+1, plm.dim], row 0 = padding (zeros).
Run: python -m src.data.embed [--bs 128]
"""
import argparse, os
from src.config import add_args, from_args, setup_hw
from src.log import log, setup, step
import numpy as np, pandas as pd, torch, yaml
from sentence_transformers import SentenceTransformer


def main():
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--bs", type=int, default=128)
    a = ap.parse_args()
    cfg = from_args(a)
    setup("embed", cfg)
    P, M = cfg["paths"], cfg["plm"]
    items = pd.read_csv(os.path.join(P["proc"], "items.csv")).sort_values("i")
    dev = setup_hw(cfg)
    with step(f"load PLM {M['name']}"):
        model = SentenceTransformer(M["name"], device=dev)
    model.max_seq_length = 128
    with step(f"encode {len(items):,} item texts (batch {a.bs})"):
        emb = model.encode(items.text.fillna("unknown item").tolist(), batch_size=a.bs,
                           show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
    assert emb.shape[1] == M["dim"], f"dim {emb.shape[1]} != plm.dim {M['dim']}"
    out = np.zeros((len(items) + 1, M["dim"]), dtype=np.float32)
    out[items.i.values] = emb
    np.save(os.path.join(P["proc"], "sem_emb.npy"), out)
    log(f"DONE saved sem_emb.npy {out.shape} (device {dev})")


if __name__ == "__main__":
    main()
