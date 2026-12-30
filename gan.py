"""KnockoffGAN with random subset swaps, following Jordon, Yoon and van der Schaar (ICLR 2019)."""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def _mlp(in_dim, out_dim, hidden_dims, dropout):
    layers = []
    width = in_dim
    for hidden in hidden_dims:
        layers += [nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.2), nn.Dropout(dropout)]
        width = hidden
    return nn.Sequential(*layers, nn.Linear(width, out_dim))


def _swap(x, x_knockoff, mask):
    """Exchange the coordinates where mask == 1."""
    return x * (1 - mask) + x_knockoff * mask, x_knockoff * (1 - mask) + x * mask


def _moment_loss(x, x_knockoff):
    """Squared differences between the means and covariances of x and its knockoffs."""
    xc = x - x.mean(dim=0, keepdim=True)
    xkc = x_knockoff - x_knockoff.mean(dim=0, keepdim=True)
    mean_loss = (x.mean(dim=0) - x_knockoff.mean(dim=0)).pow(2).mean()
    n = max(x.shape[0] - 1, 1)
    return mean_loss + (xc.T @ xc / n - xkc.T @ xkc / n).pow(2).mean()


class GANKnockoff:
    """GAN knockoffs.

    At every step a random subset of coordinates is swapped between x and its knockoff.
    The discriminator predicts which coordinates were swapped, and the generator is
    trained to make the swaps unidentifiable while matching the first two moments.
    """

    def __init__(self, z_dim=64, hidden_dims=(256, 256), dropout=0.1, lr=1e-4, n_critic=2,
                 lambda_moment=0.5, n_epochs=600, batch_size=64, device=None):
        self.z_dim = z_dim
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.lr = lr
        self.n_critic = n_critic
        self.lambda_moment = lambda_moment
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.G = None

    def _sample(self, x):
        z = torch.randn(x.shape[0], self.z_dim, device=self.device)
        return self.G(torch.cat([x, z], dim=1))

    def fit(self, X):
        X = np.asarray(X, dtype=np.float32)
        p = X.shape[1]
        self.G = _mlp(p + self.z_dim, p, self.hidden_dims, self.dropout).to(self.device)
        D = _mlp(2 * p, p, self.hidden_dims, self.dropout).to(self.device)
        opt_g = torch.optim.Adam(self.G.parameters(), lr=self.lr, betas=(0.5, 0.9))
        opt_d = torch.optim.Adam(D.parameters(), lr=self.lr, betas=(0.5, 0.9))
        loader = DataLoader(TensorDataset(torch.from_numpy(X)), batch_size=self.batch_size,
                            shuffle=True, drop_last=True)
        bce = nn.BCEWithLogitsLoss()

        self.G.train()
        D.train()
        for _ in range(self.n_epochs):
            for (x,) in loader:
                x = x.to(self.device)
                for _ in range(self.n_critic):
                    opt_d.zero_grad()
                    x_knockoff = self._sample(x).detach()
                    mask = (torch.rand_like(x) < 0.5).float()
                    loss_d = bce(D(torch.cat(_swap(x, x_knockoff, mask), dim=1)), mask)
                    loss_d.backward()
                    opt_d.step()

                opt_g.zero_grad()
                x_knockoff = self._sample(x)
                mask = (torch.rand_like(x) < 0.5).float()
                logits = D(torch.cat(_swap(x, x_knockoff, mask), dim=1))
                loss_g = bce(logits, torch.full_like(mask, 0.5))
                loss_g = loss_g + self.lambda_moment * _moment_loss(x, x_knockoff)
                loss_g.backward()
                opt_g.step()
        return self

    @torch.no_grad()
    def generate(self, X):
        if self.G is None:
            raise RuntimeError("Call fit(X) before generate(X).")
        self.G.eval()
        batches = torch.from_numpy(np.asarray(X, dtype=np.float32)).split(512)
        return np.concatenate([self._sample(x.to(self.device)).cpu().numpy() for x in batches])
