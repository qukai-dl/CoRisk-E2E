"""Core CoRisk-E2E training losses."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F

from corisk_config import LOAD, PV, WIND, ForecastBatch
from corisk_model import CoRiskE2E
from corisk_scenarios import (
    inverse_quantile_map,
    quantile_rank_transform,
    scenario_event_frequency,
    soft_rank_reconciliation,
)


def pinball_loss(y: torch.Tensor, q: torch.Tensor, taus: torch.Tensor) -> torch.Tensor:
    e = y.unsqueeze(-1) - q
    tau = taus.view(*([1] * (q.ndim - 1)), -1).to(q.device)
    return torch.maximum(tau * e, (tau - 1.0) * e).mean()


def stress_bce_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, labels.float())


def stage1_loss(model: CoRiskE2E, batch: ForecastBatch, lambda_risk: float = 1.0) -> Dict[str, torch.Tensor]:
    out = model(batch)
    if batch.y_future is None or batch.stress_label is None:
        raise ValueError("Stage 1 requires y_future and stress_label.")
    l_pin = pinball_loss(batch.y_future, out["quantiles"], model.taus)
    l_risk = stress_bce_loss(out["risk_logits"], batch.stress_label)
    return {"loss": l_pin + lambda_risk * l_risk, "pinball": l_pin, "risk": l_risk}


def stage2_loss(
    model: CoRiskE2E,
    batch: ForecastBatch,
    stress_threshold: float,
    lambda_cons: float = 1.0,
) -> Dict[str, torch.Tensor]:
    out = model(batch)
    if batch.y_future is None:
        raise ValueError("Stage 2 requires y_future.")
    x0 = quantile_rank_transform(batch.y_future, out["quantiles"].detach(), model.taus, model.cfg.rank_eps)
    l_diff = model.diffusion.loss(x0, out["cond"].detach())
    x_gen = model.diffusion.sample(out["cond"].detach(), model.cfg.n_train_scenarios)
    u = soft_rank_reconciliation(x_gen, model.cfg.soft_rank_tau)
    scenarios = inverse_quantile_map(out["quantiles"].detach(), model.taus, u)
    event_freq = scenario_event_frequency(scenarios, stress_threshold)
    l_cons = F.mse_loss(event_freq, out["risk_prob"].detach())
    return {"loss": l_diff + lambda_cons * l_cons, "diffusion": l_diff, "consistency": l_cons}


def relaxed_dispatch_surrogate(
    scenarios: torch.Tensor,
    price_buy: torch.Tensor,
    lambda_cvar: float = 0.30,
    alpha: float = 0.95,
    grid_capacity: float | None = None,
) -> torch.Tensor:
    """Simple differentiable scheduling proxy.

    Replace this block with a differentiable LP/QP layer when one is available.
    The exact reported dispatch value should still be computed by Gurobi.
    """
    net_load = scenarios[..., LOAD] - scenarios[..., WIND] - scenarios[..., PV]
    import_power = F.softplus(net_load)
    export_power = F.softplus(-net_load)
    avg_price = price_buy.mean().detach()
    sell_price = 0.85 * price_buy
    shed_penalty = 20.0 * avg_price
    curt_penalty = 0.05 * avg_price

    if grid_capacity is None:
        shed = torch.zeros_like(import_power)
    else:
        shed = F.softplus(import_power - grid_capacity)
    curtail = F.softplus(export_power - 0.1)
    stage_cost = price_buy.view(1, 1, -1) * import_power - sell_price.view(1, 1, -1) * export_power
    stage_cost = stage_cost + shed_penalty * shed + curt_penalty * curtail
    scen_cost = stage_cost.sum(dim=-1)
    eta = torch.quantile(scen_cost.detach(), alpha, dim=1, keepdim=True)
    cvar = eta.squeeze(1) + F.relu(scen_cost - eta).mean(dim=1) / (1.0 - alpha)
    return (scen_cost.mean(dim=1) + lambda_cvar * cvar).mean()


def parameter_proximity(model: CoRiskE2E, reference: Dict[str, torch.Tensor]) -> torch.Tensor:
    loss = 0.0
    for name, p in model.named_parameters():
        if p.requires_grad and name in reference:
            loss = loss + (p - reference[name].to(p.device)).pow(2).sum()
    return loss


def stage3_loss(
    model: CoRiskE2E,
    batch: ForecastBatch,
    price_buy: torch.Tensor,
    stage2_reference: Dict[str, torch.Tensor],
    lambda_risk: float = 1.0,
    lambda_dec: float = 1.0,
    lambda_prox: float = 1e-4,
) -> Dict[str, torch.Tensor]:
    out = model(batch)
    if batch.y_future is None or batch.stress_label is None:
        raise ValueError("Stage 3 requires y_future and stress_label.")
    x_gen = model.diffusion.sample(out["cond"], model.cfg.n_train_scenarios)
    u = soft_rank_reconciliation(x_gen, model.cfg.soft_rank_tau)
    scenarios = inverse_quantile_map(out["quantiles"], model.taus, u)
    l_pin = pinball_loss(batch.y_future, out["quantiles"], model.taus)
    l_risk = stress_bce_loss(out["risk_logits"], batch.stress_label)
    l_dec = relaxed_dispatch_surrogate(scenarios, price_buy, model.cfg.cvar_weight, model.cfg.cvar_alpha)
    l_prox = parameter_proximity(model, stage2_reference)
    total = l_pin + lambda_risk * l_risk + lambda_dec * l_dec + lambda_prox * l_prox
    return {"loss": total, "pinball": l_pin, "risk": l_risk, "decision": l_dec, "prox": l_prox}


def make_stage2_reference(model: CoRiskE2E) -> Dict[str, torch.Tensor]:
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters()}


def example_optimizer(model: CoRiskE2E, lr: float = 1e-3, weight_decay: float = 1e-4) -> torch.optim.Optimizer:
    return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=weight_decay)
