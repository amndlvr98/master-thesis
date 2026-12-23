"""STAGE 4  MODELS  (thesis 7.3-7.8, 7.11, 7.12)
    blocks.py     score helpers, PCA / whitening, popularity prior, SASRec / GRU encoders, LightGCN graph, the frozen evidence tables
    experts.py    ExpertNet   stage 1 of the staged scheme: experts S, Q, C + prior on the shrinkage item representation (family afhe, acc staged)
    fusion.py     Fuser, Fused, Adjust   stage 2: availability-masked calibrated gate over frozen experts; the staged model at inference; baseline views
    joint.py      JointNet    one network, one loss: learned baselines, the gated prototype (proto), the accuracy track (acc)
    baselines.py  Popularity, SemKnn, PriorOnly
    longtail.py   ColdGenNet (ALDI/Heater style), TailCtxNet (CITIES style), AdaptorNet (UniSRec style): simplified re-implementations
`build_model` is the only constructor the other stages use."""
from .baselines import Popularity, PriorOnly, SemKnn
from .blocks import ENCODERS, EvidenceTables, Graph, Prior, dot_scores, pca_basis, pca_init, per_item
from .experts import ExpertNet
from .fusion import BIN_EDGES, Adjust, Fused, Fuser, bin_of
from .joint import JointNet, resolve
from .longtail import AdaptorNet, ColdGenNet, TailCtxNet


LONGTAIL = {"coldgen": ColdGenNet, "tailctx": TailCtxNet, "unisrec": AdaptorNet}
__all__ = ["ENCODERS", "AdaptorNet", "ColdGenNet", "TailCtxNet", "BIN_EDGES", "Adjust", "EvidenceTables", "ExpertNet", "Fused", "Fuser", "Graph", "JointNet", "Popularity", "Prior", "PriorOnly", "SemKnn",
           "bin_of", "build_model", "dot_scores", "pca_basis", "pca_init", "per_item", "resolve"]


def build_model(cfg, data, bare=False, base_data=None):
    """bare=True: the expert net alone (stage 1 trains it); otherwise the complete model, for the staged scheme Fused(experts, fuser).
    base_data: the data the gate was trained on when `data` is the refit data; the gate's fixed text features must not change with the refit."""
    if cfg.family == "popularity":
        return Popularity(data.p.counts)
    if cfg.family == "knn":
        return SemKnn(data.T)
    if cfg.family == "prior":
        return PriorOnly(cfg, data)
    if cfg.family in LONGTAIL:
        return LONGTAIL[cfg.family](cfg, data)
    if cfg.train.scheme == "staged":
        net = ExpertNet(cfg, data)
        return net if bare else Fused(net, Fuser(cfg, base_data or data))
    return JointNet(cfg, data)
