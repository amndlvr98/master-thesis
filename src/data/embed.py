"""Frozen PLM item embeddings -> data/proc/sem_emb.npy, shape [n_items+1, plm.dim], row 0 = padding (zeros).
Run: python -m src.data.embed [--bs 128]
"""
import argparse, os
import numpy as np, pandas as pd, torch, yaml
from sentence_transformers import SentenceTransformer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--bs", type=int, default=128)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    P, M = cfg["paths"], cfg["plm"]
    items = pd.read_csv(os.path.join(P["proc"], "items.csv")).sort_values("i")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(M["name"], device=dev)
    model.max_seq_length = 128
    emb = model.encode(items.text.fillna("unknown item").tolist(), batch_size=a.bs,
                       show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
    assert emb.shape[1] == M["dim"], f"dim {emb.shape[1]} != plm.dim {M['dim']}"
    out = np.zeros((len(items) + 1, M["dim"]), dtype=np.float32)
    out[items.i.values] = emb
    np.save(os.path.join(P["proc"], "sem_emb.npy"), out)
    print("saved", out.shape, "device", dev)


if __name__ == "__main__":
    main()
