"""Knockoff generation, network fitting and feature selection in one call."""
import numpy as np
import torch

from .network import train_network
from .selection import select_features
from .statistics import filter_statistics, gradient_statistics


def select_with_knockoffs(X, X_knockoff, y, q=0.2, device=None, **network_args):
    """Select features of X associated with y at target FDR q, given their knockoffs.

    network_args are passed to train_network, e.g. n_epochs or batch_size.  Returns a
    dict with "W" and "selected", each holding a "filter" and a "gradient" entry.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = train_network(X, X_knockoff, y, device=device, **network_args)
    W = {
        "filter": filter_statistics(model),
        "gradient": gradient_statistics(model, X, X_knockoff, y, device=device),
    }
    return {"W": W, "selected": {name: select_features(w, q) for name, w in W.items()}}


def knockoff_select(X, y, generator, q=0.2, device=None, **network_args):
    """Generate knockoffs of X, then select features associated with y at target FDR q.

    Parameters
    ----------
    X : array (n, p), standardized features.
    y : array (n,), continuous or 0/1 outcome.
    generator : object with fit(X) and generate(X), such as DiffusionKnockoff or any
        generator in the benchmarks package.

    Returns
    -------
    The output of select_with_knockoffs, with the knockoffs added as "X_knockoff".
    """
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    X_knockoff = generator.fit(X).generate(X)
    result = select_with_knockoffs(X, X_knockoff, y, q=q, device=device, **network_args)
    return {"X_knockoff": X_knockoff, **result}
