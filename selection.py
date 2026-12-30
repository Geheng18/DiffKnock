"""Knockoff+ feature selection."""
import numpy as np


def select_features(W, q=0.2):
    """Return the indices of the selected features at target FDR q.

    For a threshold t the knockoff+ estimate of the false discovery proportion is
    (1 + #{W_j <= -t}) / #{W_j >= t}.  Thresholds are tried from the largest |W_j|
    downwards, and the first one whose estimate is at most q is used.  At least
    1/q features must pass it, so the result is either empty or has 1/q or more.
    """
    W = np.asarray(W)
    for t in np.unique(np.abs(W[W != 0]))[::-1]:
        n_selected = np.sum(W >= t)
        if n_selected > 0 and (1 + np.sum(W <= -t)) / n_selected <= q:
            return np.where(W >= t)[0]
    return np.array([], dtype=int)
