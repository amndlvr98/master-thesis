import numpy as np

SEGS = ["head", "mid", "tail", "few", "cold"]  # ids 0..4


def assign(counts, few_max, tail_max, mid_max):
    """counts: train interactions per item id (index 0 = padding). Returns int8 segment ids."""
    seg = np.zeros(len(counts), dtype=np.int8)  # head
    seg[counts <= mid_max] = 1
    seg[counts <= tail_max] = 2
    seg[counts <= few_max] = 3
    seg[counts == 0] = 4  # true cold: unseen in training
    return seg
