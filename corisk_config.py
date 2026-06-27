"""Shared configuration and batch containers for CoRisk-E2E."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch


TASKS = ("load", "wind", "pv")
LOAD, WIND, PV = 0, 1, 2


@dataclass
class CoRiskConfig:
    history: int = 72
    horizon: int = 24
    n_targets: int = 3
    n_quantiles: int = 23
    d_model: int = 64
    n_heads: int = 4
    n_encoder_layers: int = 2
    adapter_bottleneck: int = 32
    dropout: float = 0.2
    diffusion_steps: int = 100
    reverse_steps: int = 20
    n_train_scenarios: int = 64
    n_eval_scenarios: int = 100
    gamma: float = 0.90
    cvar_alpha: float = 0.95
    cvar_weight: float = 0.30
    rank_eps: float = 1e-4
    soft_rank_tau: float = 0.05
    risk_temperature: float = 1.0


@dataclass
class ForecastBatch:
    """Minimal batch used by the core model."""

    y_hist: torch.Tensor
    x_obs_hist: torch.Tensor
    x_nwp_future: torch.Tensor
    x_task_future: Dict[str, torch.Tensor]
    y_future: Optional[torch.Tensor] = None
    stress_label: Optional[torch.Tensor] = None
    pv_daylight: Optional[torch.Tensor] = None
    capacities: Optional[torch.Tensor] = None
