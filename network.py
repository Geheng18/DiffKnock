"""Prediction network, fitted jointly on the features and their knockoffs."""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class KnockoffNet(nn.Module):
    """Pairwise filter layer followed by a multilayer perceptron."""

    def __init__(self, input_dim, hidden_dims=(50, 20), dropout=0.1):
        super().__init__()
        self.filter_weights = nn.Parameter(torch.ones(input_dim, 2) * 0.5)
        layers = []
        width = input_dim
        for hidden in hidden_dims:
            layers += [nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout)]
            width = hidden
        layers.append(nn.Linear(width, 1))
        self.mlp = nn.Sequential(*layers)

    def normalized_filters(self):
        """Filter weights (z, z_tilde), scaled so that |z| + |z_tilde| = 1 for each feature."""
        z, z_tilde = self.filter_weights[:, 0], self.filter_weights[:, 1]
        norm = torch.abs(z) + torch.abs(z_tilde) + 1e-8
        return z / norm, z_tilde / norm

    def forward(self, x, x_knockoff):
        z, z_tilde = self.normalized_filters()
        return self.mlp(x * z.unsqueeze(0) + x_knockoff * z_tilde.unsqueeze(0)).squeeze(-1)


def train_network(X, X_knockoff, y, hidden_dims=(50, 20), dropout=0.1, n_epochs=300,
                  batch_size=64, lr=1e-3, weight_decay=1e-4, device="cpu"):
    """Fit KnockoffNet with squared-error loss, for continuous or 0/1 outcomes."""
    model = KnockoffNet(X.shape[1], hidden_dims, dropout).to(device)
    data = TensorDataset(torch.FloatTensor(X), torch.FloatTensor(X_knockoff), torch.FloatTensor(y))
    loader = DataLoader(data, batch_size=batch_size, shuffle=True)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    model.train()
    for _ in range(n_epochs):
        for xb, xkb, yb in loader:
            xb, xkb, yb = xb.to(device), xkb.to(device), yb.to(device)
            optimizer.zero_grad()
            criterion(model(xb, xkb), yb).backward()
            optimizer.step()
    return model.eval()
