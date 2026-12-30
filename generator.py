"""DiffKnock knockoff generator."""
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .diffusion import DDPM, DiffusionTransformer


class DiffusionKnockoff:
    """Knockoffs from a diffusion model, with each knockoff row tied to its observation.

    Parameters
    ----------
    t_star : int
        Diffusion level, between 1 and n_timesteps, to which the observed rows are
        noised before being denoised into knockoffs.  Small values keep knockoffs
        close to the data and large values make them nearly independent of it.  The
        best value depends on the number of features.
    n_epochs, batch_size, lr : training settings of the diffusion model.
    """

    def __init__(self, t_star, n_epochs=600, batch_size=64, lr=1e-4, n_timesteps=1000, device=None):
        self.t_star = int(t_star)
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.n_timesteps = n_timesteps
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ddpm = None

    def fit(self, X):
        """Train the diffusion model on standardized features X of shape (n, p)."""
        rows = torch.FloatTensor(np.asarray(X)).unsqueeze(1)  # each row is a sequence of length 1
        loader = DataLoader(TensorDataset(rows), batch_size=self.batch_size, shuffle=True,
                            pin_memory=torch.cuda.is_available())

        model = DiffusionTransformer(input_dim=rows.shape[2])
        self.ddpm = DDPM(model, n_timesteps=self.n_timesteps, device=self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.n_epochs)

        model.train()
        for _ in range(self.n_epochs):
            for (batch,) in loader:
                batch = batch.to(self.device)
                t = torch.randint(0, self.n_timesteps, (batch.shape[0],), device=self.device)
                loss = self.ddpm.loss(batch, t)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
        return self

    def generate(self, X):
        """Return one knockoff copy of X.  Dropout stays active while sampling."""
        if self.ddpm is None:
            raise RuntimeError("Call fit(X) before generate(X).")
        x0 = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=self.device).unsqueeze(1)
        return self.ddpm.sample_tied(x0, self.t_star).squeeze(1).cpu().numpy()
