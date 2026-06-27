"""Rank reconciliation and scenario construction."""

from __future__ import annotations

from typing import Dict, Tuple

import torch

from corisk_config import LOAD, PV, WIND, ForecastBatch
from corisk_model import CoRiskE2E


def quantile_rank_transform(
    y: torch.Tensor, quantiles: torch.Tensor, taus: torch.Tensor, eps: float = 1e-4
) -> torch.Tensor:
    """Map observed power values to Gaussianized pseudo-ranks."""
    taus = taus.to(y.device)
    idx = (y.unsqueeze(-1) > quantiles).sum(dim=-1) - 1
    idx0 = idx.clamp(0, quantiles.size(-1) - 2)
    idx1 = idx0 + 1
    q0 = torch.gather(quantiles, -1, idx0.unsqueeze(-1)).squeeze(-1)
    q1 = torch.gather(quantiles, -1, idx1.unsqueeze(-1)).squeeze(-1)
    t0 = taus[idx0]
    t1 = taus[idx1]
    w = ((y - q0) / (q1 - q0).clamp_min(1e-6)).clamp(0.0, 1.0)
    u = (t0 + w * (t1 - t0)).clamp(eps, 1.0 - eps)
    normal = torch.distributions.Normal(0.0, 1.0)
    return normal.icdf(u)


def inverse_quantile_map(quantiles: torch.Tensor, taus: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Map ranks u to power values through predicted inverse marginals."""
    taus = taus.to(u.device)
    q = quantiles.unsqueeze(1).expand(-1, u.size(1), -1, -1, -1)
    idx = (u.unsqueeze(-1) > taus.view(1, 1, 1, 1, -1)).sum(dim=-1) - 1
    idx0 = idx.clamp(0, quantiles.size(-1) - 2)
    idx1 = idx0 + 1
    q0 = torch.gather(q, -1, idx0.unsqueeze(-1)).squeeze(-1)
    q1 = torch.gather(q, -1, idx1.unsqueeze(-1)).squeeze(-1)
    t0 = taus[idx0]
    t1 = taus[idx1]
    w = ((u - t0) / (t1 - t0).clamp_min(1e-6)).clamp(0.0, 1.0)
    return q0 + w * (q1 - q0)


def hard_rank_reconciliation(x: torch.Tensor) -> torch.Tensor:
    """Convert generated latent ranks into stratified empirical ranks."""
    s = x.size(1)
    order = torch.argsort(x, dim=1)
    ranks = torch.empty_like(order, dtype=x.dtype)
    rank_values = torch.arange(1, s + 1, device=x.device, dtype=x.dtype).view(1, s, 1, 1)
    ranks.scatter_(1, order, rank_values.expand_as(ranks))
    return (ranks - 0.5) / s


def soft_rank_reconciliation(x: torch.Tensor, tau: float) -> torch.Tensor:
    """Differentiable approximation used during Stage 3."""
    diff = x.unsqueeze(2) - x.unsqueeze(1)
    soft_rank = 1.0 + torch.sigmoid(diff / tau).sum(dim=2) - 0.5
    return (soft_rank - 0.5) / x.size(1)


def scenario_event_frequency(
    scenarios: torch.Tensor,
    stress_threshold: float,
    temperature: float = 0.02,
    reserve_req: torch.Tensor | None = None,
    capacity_avail: torch.Tensor | None = None,
) -> torch.Tensor:
    net_load = scenarios[..., LOAD] - scenarios[..., WIND] - scenarios[..., PV]
    if reserve_req is not None and capacity_avail is not None:
        score = net_load + reserve_req.unsqueeze(1) - capacity_avail.unsqueeze(1)
    else:
        score = net_load - stress_threshold
    return torch.sigmoid(score / temperature).mean(dim=1)


def generate_scenarios(
    model: CoRiskE2E,
    batch: ForecastBatch,
    n_scenarios: int,
    soft_rank: bool = False,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    out = model(batch)
    x = model.diffusion.sample(out["cond"], n_scenarios)
    if soft_rank:
        u = soft_rank_reconciliation(x, model.cfg.soft_rank_tau)
    else:
        u = hard_rank_reconciliation(x)
    scenarios = inverse_quantile_map(out["quantiles"], model.taus, u)
    return scenarios, out
