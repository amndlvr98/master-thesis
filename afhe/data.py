"""Everything the models need from the database, loaded once: protocol arrays, text embeddings, token counts, a data id."""
import hashlib
from dataclasses import dataclass
import numpy as np
from .s2_protocol import Protocol, load_protocol
from .s3_embed import load_embeddings


@dataclass
class Data:
    p: Protocol
    T: np.ndarray      # text embeddings [n_items+1, D] (row 0 = padding)
    ntok: np.ndarray   # tokens in the item text [n_items+1]
    L: int             # max history length
    id: str            # identifies the exact protocol + embeddings (runs made on other data are ignored)


def load_data(db, cfg):
    for s in ("protocol", "embed"):
        r = db.stage_get(s)
        assert r and r["status"] == "done", f"stage '{s}' is not done; run:  python -m afhe prepare"
    p = load_protocol(db, cfg)
    ntok = np.zeros(p.n_items + 1, np.float32)
    for item, n in db.all("SELECT item, n_tokens FROM items"):
        ntok[item] = n or 0
    did = hashlib.sha1((db.stage_get("protocol")["input_hash"] + db.stage_get("embed")["input_hash"]).encode()).hexdigest()[:8]
    return Data(p, load_embeddings(db, cfg), ntok, cfg.protocol.max_seq_len, did)
