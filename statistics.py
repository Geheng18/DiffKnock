"""Knockoff statistics W_j.  Large positive values are evidence that feature j matters."""
import numpy as np
import torch
import torch.nn as nn


def filter_statistics(model):
    """W_j = (w_j z_j)^2 - (w_j z_tilde_j)^2, where w is the product of the MLP weight matrices."""
    with torch.no_grad():
        z, z_tilde = model.normalized_filters()
        linear = [m for m in model.mlp if isinstance(m, nn.Linear)]
        w = linear[-1].weight
        for layer in reversed(linear[:-1]):
            w = w @ layer.weight
    w, z, z_tilde = w.squeeze(0).cpu().numpy(), z.cpu().numpy(), z_tilde.cpu().numpy()
    return (w * z) ** 2 - (w * z_tilde) ** 2


def gradient_statistics(model, X, X_knockoff, y, batch_size=100, device="cpu"):
    """W_j = mean |dL/dx_j| - mean |dL/dx_tilde_j| under squared-error loss L."""
    model.eval()
    criterion = nn.MSELoss()
    total, total_knockoff = np.zeros(X.shape[1]), np.zeros(X.shape[1])
    for start in range(0, len(X), batch_size):
        rows = slice(start, start + batch_size)
        xb = torch.FloatTensor(X[rows]).to(device).requires_grad_(True)
        xkb = torch.FloatTensor(X_knockoff[rows]).to(device).requires_grad_(True)
        yb = torch.FloatTensor(y[rows]).to(device)
        grad, grad_knockoff = torch.autograd.grad(criterion(model(xb, xkb), yb), [xb, xkb])
        total += grad.abs().sum(dim=0).cpu().numpy()
        total_knockoff += grad_knockoff.abs().sum(dim=0).cpu().numpy()
    return total / len(X) - total_knockoff / len(X)
