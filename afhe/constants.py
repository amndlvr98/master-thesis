"""Names shared by every stage: target segments (thesis 6.4) and the three evidence experts (thesis 7.5)."""

# ---- target segments, defined on TRAINING counts (s2_protocol.segment_ids); the integer ids are stored in the database
SEGMENTS = ("head", "mid", "tail", "few", "cold")
HEAD, MID, TAIL, FEW, COLD = range(len(SEGMENTS))
WARM_IDS = (HEAD, MID, TAIL, FEW)               # items with training evidence: the segments of the warm-macro average
SPARSE_IDS = (TAIL, FEW, COLD)                  # the "Sparse" aggregate: everything below Head and Mid
WARM_SEGMENTS = tuple(SEGMENTS[i] for i in WARM_IDS)

# ---- experts; the letters are the values of `model.branches` in the configuration and the column suffixes of the gate tables
SEMANTIC, SEQUENTIAL, COLLABORATIVE = "L", "M", "G"      # S: text (language) | Q: sequence model | C: graph
BRANCHES = (SEMANTIC, SEQUENTIAL, COLLABORATIVE)
