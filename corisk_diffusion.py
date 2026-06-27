"""Rank-space conditional diffusion model."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from corisk_config import CoRiskConfig


class DiffusionDenoiser(nn.Module):
    """Noise predictor epsilon_phi(x_n, n | c_t)."""

    def __init__(self, cfg: CoRiskConfig):
        super().__init__()
        self.step_embed = nn.Embedding(cfg.diffusion_steps, cfg.d_model)
        self.in_proj = nn.Linear(3 + cfg.d_model * 2, cfg.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=4 * cfg.d_model,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
        )
        self.net = nn.TransformerEncoder(layer, num_layers=2)
        self.out = nn.Linear(cfg.d_model, 3)

    def forward(self, x_noisy: torch.Tensor, step: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        e = self.step_embed(step).unsqueeze(1).expand(-1, x_noisy.size(1), -1)
        h = self.in_proj(torch.cat([x_noisy, cond, e], dim=-1))
        return self.out(self.net(h))


class RankDiffusion(nn.Module):
    def __init__(self, cfg: CoRiskConfig):
        super().__init__()
        self.cfg = cfg
        self.denoiser = DiffusionDenoiser(cfg)
        betas = torch.linspace(1e-4, 0.02, cfg.diffusion_steps)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bar", alpha_bar)

    def q_sample(self, x0: torch.Tensor, step: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        ab = self.alpha_bar[step].view(-1, 1, 1)
        return torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * noise

    def loss(self, x0: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        b = x0.size(0)
        step = torch.randint(0, self.cfg.diffusion_steps, (b,), device=x0.device)
        noise = torch.randn_like(x0)
        x_noisy = self.q_sample(x0, step, noise)
        pred = self.denoiser(x_noisy, step, cond)
        return F.mse_loss(pred, noise)

    def sample(self, cond: torch.Tensor, n_scenarios: int, reverse_steps: Optional[int] = None) -> torch.Tensor:
        reverse_steps = reverse_steps or self.cfg.reverse_steps
        b, h, _ = cond.shape
        cond_rep = cond.repeat_interleave(n_scenarios, dim=0)
        x = torch.randn(b * n_scenarios, h, 3, device=cond.device)
        schedule = torch.linspace(self.cfg.diffusion_steps - 1, 0, reverse_steps, device=cond.device).long()
        for step_value in schedule:
            step = torch.full((x.size(0),), int(step_value.item()), device=cond.device, dtype=torch.long)
            beta = self.betas[step].view(-1, 1, 1)
            alpha = self.alphas[step].view(-1, 1, 1)
            ab = self.alpha_bar[step].view(-1, 1, 1)
            eps = self.denoiser(x, step, cond_rep)
            mean = (x - beta / torch.sqrt(1.0 - ab) * eps) / torch.sqrt(alpha)
            if step_value.item() > 0:
                x = mean + torch.sqrt(beta) * torch.randn_like(x)
            else:
                x = mean
        return x.view(b, n_scenarios, h, 3)
