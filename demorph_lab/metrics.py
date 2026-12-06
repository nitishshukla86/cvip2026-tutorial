"""Evaluation: Hungarian matching of outputs to parents, restoration accuracy at a fixed FMR, rank-1 retrieval."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from .arcface import THRESHOLD


def hungarian(sim):
    """sim[i, j] = similarity of output i to parent j. Returns [(output, parent), ...] maximising total similarity."""
    rows, cols = linear_sum_assignment(-np.asarray(sim))
    return list(zip(rows.tolist(), cols.tolist()))


def restoration_accuracy(sim, pairs=None, tau=THRESHOLD):
    """Fraction of parents whose matched output passes the matcher threshold."""
    pairs = pairs or hungarian(sim)
    return float(np.mean([sim[i][j] >= tau for i, j in pairs]))


def rank1(query, gallery, gallery_ids, true_ids):
    """Each query embedding searches the gallery; a hit when the top match is one of the true identities."""
    top = (query @ gallery.T).argmax(1).tolist()
    return [gallery_ids[k] in true_ids for k in top], [gallery_ids[k] for k in top]


def geometry(m, a, b):
    """Morph-parent triangle in an embedding space: balance (projection on the A-B axis, 0.5 = midway), off-axis distance."""
    ab = b - a
    t = float((m - a) @ ab / (ab @ ab))
    return t, float(np.linalg.norm(m - (a + t * ab)))
