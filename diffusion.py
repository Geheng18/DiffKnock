"""Transformer denoiser and denoising diffusion model used to build knockoffs."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freq = torch.exp(torch.arange(half, device=t.device) * -(math.log(10000) / (half - 1)))
        angles = t[:, None] * freq[None, :]
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class ConditionalLayerNorm(nn.Module):
    """Layer normalization whose scale and shift depend on the time embedding."""

    def __init__(self, dim, time_dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.scale = nn.Linear(time_dim, dim)
        self.shift = nn.Linear(time_dim, dim)

    def forward(self, x, t_emb):
        scale = self.scale(t_emb).unsqueeze(1)
        shift = self.shift(t_emb).unsqueeze(1)
        return self.norm(x) * (1 + scale) + shift


class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, dim_head, time_dim, dropout):
        super().__init__()
        self.heads = heads
        self.scale = dim_head ** -0.5

        self.norm1 = ConditionalLayerNorm(dim, time_dim)
        self.to_qkv = nn.Linear(dim, dim_head * heads * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(dim_head * heads, dim), nn.Dropout(dropout))

        self.norm2 = ConditionalLayerNorm(dim, time_dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, t_emb):
        b, length, _ = x.shape
        qkv = self.to_qkv(self.norm1(x, t_emb)).chunk(3, dim=-1)
        q, k, v = (m.view(b, length, self.heads, -1).transpose(1, 2) for m in qkv)
        attn = (torch.matmul(q, k.transpose(-1, -2)) * self.scale).softmax(dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, length, -1)
        x = x + self.to_out(out)
        return x + self.mlp(self.norm2(x, t_emb))


class DiffusionTransformer(nn.Module):
    """Predicts the noise in x_t.  Input and output have shape (batch, length, input_dim)."""

    def __init__(self, input_dim, hidden_dim=256, depth=6, heads=8, dim_head=32,
                 time_dim=128, dropout=0.1, max_len=1000):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim * 4),
            nn.GELU(),
            nn.Linear(time_dim * 4, time_dim),
        )
        self.input_proj = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len, hidden_dim))
        self.blocks = nn.ModuleList(
            [TransformerBlock(hidden_dim, heads, dim_head, time_dim, dropout) for _ in range(depth)]
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, input_dim)

    def forward(self, x, t):
        t_emb = self.time_mlp(t)
        h = self.input_proj(x) + self.pos_embedding[:, :x.shape[1], :]
        for block in self.blocks:
            h = block(h, t_emb)
        return self.output_proj(self.output_norm(h))


class DDPM:
    """Denoising diffusion model with a clipped cosine noise schedule."""

    def __init__(self, model, n_timesteps=1000, beta_min=1e-4, beta_max=0.02, device="cpu"):
        self.model = model.to(device)
        self.n_timesteps = n_timesteps
        self.device = device

        betas = self._cosine_schedule(n_timesteps, beta_min, beta_max).to(device)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        alpha_bar_prev = torch.cat([torch.ones(1, device=device), alpha_bar[:-1]])

        self.betas = betas
        self.sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
        self.sqrt_alpha_bar = torch.sqrt(alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)
        self.posterior_variance = betas * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)

    @staticmethod
    def _cosine_schedule(n_timesteps, beta_min, beta_max, s=0.008):
        x = torch.linspace(0, n_timesteps, n_timesteps + 1)
        alpha_bar = torch.cos(((x / n_timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alpha_bar = alpha_bar / alpha_bar[0]
        return torch.clip(1 - alpha_bar[1:] / alpha_bar[:-1], beta_min, beta_max)

    @staticmethod
    def _at(values, t):
        return values.gather(-1, t).view(-1, 1, 1)

    def add_noise(self, x0, t, noise=None):
        """Draw x_t from q(x_t | x_0)."""
        if noise is None:
            noise = torch.randn_like(x0)
        return self._at(self.sqrt_alpha_bar, t) * x0 + self._at(self.sqrt_one_minus_alpha_bar, t) * noise

    def loss(self, x0, t):
        """Mean squared error between the added and the predicted noise."""
        noise = torch.randn_like(x0)
        return F.mse_loss(self.model(self.add_noise(x0, t, noise), t), noise)

    @torch.no_grad()
    def denoise_step(self, x, step):
        """One reverse step, from diffusion level `step` to `step - 1`."""
        t = torch.full((x.shape[0],), step, device=self.device, dtype=torch.long)
        mean = self._at(self.sqrt_recip_alphas, t) * (
            x - self._at(self.betas, t) * self.model(x, t) / self._at(self.sqrt_one_minus_alpha_bar, t)
        )
        if step == 0:
            return mean
        return mean + torch.sqrt(self._at(self.posterior_variance, t)) * torch.randn_like(x)

    @torch.no_grad()
    def sample_tied(self, x0, t_star):
        """Noise the observed rows to level t_star, then denoise them back to level 0.

        Row i of the output starts from row i of x0, so each knockoff row stays
        tied to its own observation.  A smaller t_star gives a stronger tie.
        """
        if not 1 <= t_star <= self.n_timesteps:
            raise ValueError(f"t_star must be between 1 and {self.n_timesteps}, got {t_star}")
        t = torch.full((x0.shape[0],), t_star - 1, device=self.device, dtype=torch.long)
        x = self.add_noise(x0, t)
        for step in reversed(range(t_star)):
            x = self.denoise_step(x, step)
        return x
