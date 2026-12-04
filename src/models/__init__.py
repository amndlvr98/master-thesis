def build(name, cfg, sp):
    if name == "sasrec":
        from .sasrec import SASRec
        return SASRec(sp["n_items"], cfg)
    raise ValueError(f"unknown model: {name}")
