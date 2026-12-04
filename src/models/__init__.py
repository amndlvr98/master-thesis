def build(name, cfg, sp):
    if name == "sasrec":
        from .sasrec import SASRec
        return SASRec(sp["n_items"], cfg)
    if name == "mamba":
        from .mamba import MambaRec
        return MambaRec(sp["n_items"], cfg)
    if name == "lightgcn":
        from .lightgcn import LightGCN
        return LightGCN(sp, cfg)
    if name == "afhe":
        from .afhe import AFHE
        return AFHE(sp, cfg)
    raise ValueError(f"unknown model: {name}")
