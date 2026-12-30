"""Autoencoder knockoffs: a low-dimensional reconstruction plus homoscedastic noise."""
import numpy as np
import torch
import torch.nn as nn

ACTIVATIONS = {"relu": nn.ReLU, "elu": nn.ELU}


def estimate_n_factors(X, var_explained=0.90, max_frac=0.5):
    """Number of principal components that explain a fraction var_explained of the variance."""
    X = np.asarray(X, dtype=np.float64)
    p = X.shape[1]
    ev = np.linalg.svd(X - X.mean(axis=0), full_matrices=False, compute_uv=False) ** 2
    if ev.sum() <= 0:
        return 1
    k = int(np.searchsorted(np.cumsum(ev) / ev.sum(), var_explained) + 1)
    return max(1, min(k, int(max_frac * p)))


class AutoencoderKnockoff:
    """Autoencoder knockoffs with one hidden layer and a linear decoder.

    The bottleneck width is n_factors or, when that is None, the number of principal
    components that explain a fraction var_explained of the variance.
    """

    def __init__(self, n_factors=None, var_explained=0.90, activation="relu", lr=1e-4,
                 n_epochs=600, device=None):
        self.n_factors = n_factors
        self.var_explained = var_explained
        self.activation = ACTIVATIONS[activation]
        self.lr = lr
        self.n_epochs = n_epochs
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float32)
        p = X.shape[1]
        r = self.n_factors or estimate_n_factors(X, self.var_explained)
        self.net = nn.Sequential(nn.Linear(p, r), self.activation(), nn.Linear(r, p)).to(self.device)
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        criterion = nn.MSELoss()
        x = torch.FloatTensor(X).to(self.device)
        for _ in range(self.n_epochs):
            optimizer.zero_grad()
            criterion(self.net(x), x).backward()
            optimizer.step()
        return self

    def generate(self, X):
        if self.net is None:
            raise RuntimeError("Call fit(X) before generate(X).")
        X = np.asarray(X, dtype=np.float32)
        with torch.no_grad():
            reconstruction = self.net(torch.FloatTensor(X).to(self.device)).cpu().numpy()
        sigma = np.sqrt(np.sum((X - reconstruction) ** 2) / X.size)
        return reconstruction + sigma * np.random.randn(*X.shape)
