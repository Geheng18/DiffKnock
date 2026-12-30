"""Second-order Gaussian model-X knockoffs with the equicorrelated construction."""
import numpy as np


class GaussianKnockoff:
    """Gaussian knockoffs with s_j = min(2 * lambda_min(Sigma), s_cap) for every feature.

    Parameters
    ----------
    ridge : float
        Added to the diagonal of the sample covariance.
    s_cap : float
        Upper bound on s_j.  The standard construction for standardized features uses
        1.0.  Smaller values keep knockoffs closer to the data, which lowers power.
    """

    def __init__(self, ridge=1e-4, s_cap=1.0):
        self.ridge = ridge
        self.s_cap = s_cap
        self.shrink = None
        self.noise_root = None

    def fit(self, X):
        X = np.asarray(X)
        n, p = X.shape
        Xc = X - X.mean(axis=0, keepdims=True)
        sigma = Xc.T @ Xc / max(n - 1, 1) + self.ridge * np.eye(p)
        sigma_inv = np.linalg.inv(sigma)

        s = min(2.0 * float(np.linalg.eigvalsh(sigma).min()), self.s_cap)
        if s <= 0:
            s = 1e-3
        D = s * np.eye(p)

        # Conditional covariance of the knockoffs given X: 2D - D Sigma^{-1} D
        V = 2 * D - D @ sigma_inv @ D
        V = 0.5 * (V + V.T) + self.ridge * np.eye(p)
        try:
            self.noise_root = np.linalg.cholesky(V).T
        except np.linalg.LinAlgError:
            w, U = np.linalg.eigh(V)
            self.noise_root = (U * np.sqrt(np.clip(w, 0.0, None))) @ U.T
        self.shrink = np.eye(p) - sigma_inv @ D
        return self

    def generate(self, X):
        if self.shrink is None:
            raise RuntimeError("Call fit(X) before generate(X).")
        X = np.asarray(X)
        mean = X.mean(axis=0, keepdims=True)
        noise = np.random.standard_normal(size=X.shape)
        return (X - mean) @ self.shrink + noise @ self.noise_root + mean
