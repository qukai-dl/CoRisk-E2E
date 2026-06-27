"""Public entry point for the compact CoRisk-E2E implementation.

Import from this file if you want a single stable API. The implementation is
split across smaller modules for readability.
"""

from corisk_config import CoRiskConfig, ForecastBatch, LOAD, PV, TASKS, WIND
from corisk_diffusion import DiffusionDenoiser, RankDiffusion
from corisk_layers import MonotoneQuantileHead, PositionalEncoding, ResidualAdapter, RiskRouter
from corisk_losses import (
    example_optimizer,
    make_stage2_reference,
    parameter_proximity,
    pinball_loss,
    relaxed_dispatch_surrogate,
    stage1_loss,
    stage2_loss,
    stage3_loss,
    stress_bce_loss,
)
from corisk_model import CoRiskE2E
from corisk_scenarios import (
    generate_scenarios,
    hard_rank_reconciliation,
    inverse_quantile_map,
    quantile_rank_transform,
    scenario_event_frequency,
    soft_rank_reconciliation,
)
from corisk_scheduler import MicrogridParams, solve_exact_milp_dispatch


__all__ = [
    "CoRiskConfig",
    "ForecastBatch",
    "TASKS",
    "LOAD",
    "WIND",
    "PV",
    "PositionalEncoding",
    "ResidualAdapter",
    "RiskRouter",
    "MonotoneQuantileHead",
    "DiffusionDenoiser",
    "RankDiffusion",
    "CoRiskE2E",
    "pinball_loss",
    "stress_bce_loss",
    "quantile_rank_transform",
    "inverse_quantile_map",
    "hard_rank_reconciliation",
    "soft_rank_reconciliation",
    "scenario_event_frequency",
    "generate_scenarios",
    "stage1_loss",
    "stage2_loss",
    "stage3_loss",
    "relaxed_dispatch_surrogate",
    "parameter_proximity",
    "make_stage2_reference",
    "example_optimizer",
    "MicrogridParams",
    "solve_exact_milp_dispatch",
]
