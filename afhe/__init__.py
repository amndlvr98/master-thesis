"""AFHE-Rec: Adaptive Fusion of Heterogeneous Evidence for sequential recommendation (thesis: docs/PROPOSAL.md).
Stages (one CLI command each, all state lives in one SQLite database per profile):
  1 data -> 2 protocol -> 3 embed -> 4/5 tune, train (SASRec backbone) -> 6 eval -> 7 analyze -> 8 stats -> 9 report"""
__version__ = "0.1"
