"""Main CoRisk-E2E neural model."""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from corisk_config import TASKS, CoRiskConfig, ForecastBatch
from corisk_diffusion import RankDiffusion
from corisk_layers import MonotoneQuantileHead, PositionalEncoding, ResidualAdapter, RiskRouter


class CoRiskE2E(nn.Module):
    def __init__(
        self,
        cfg: CoRiskConfig,
        d_obs: int,
        d_nwp: int,
        d_task: Dict[str, int],
        quantile_levels: Optional[Iterable[float]] = None,
    ):
        super().__init__()
        self.cfg = cfg
        taus = list(quantile_levels) if quantile_levels is not None else np.linspace(0.01, 0.99, cfg.n_quantiles)
        self.register_buffer("taus", torch.tensor(taus, dtype=torch.float32))

        self.input_proj = nn.Linear(cfg.n_targets + d_obs, cfg.d_model)
        self.pos = PositionalEncoding(cfg.history, cfg.d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=4 * cfg.d_model,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_encoder_layers)
        self.lead_embed = nn.Embedding(cfg.horizon, cfg.d_model)
        self.nwp_proj = nn.Linear(d_nwp, cfg.d_model)
        self.cross_attn = nn.MultiheadAttention(cfg.d_model, cfg.n_heads, dropout=cfg.dropout, batch_first=True)

        self.task_proj = nn.ModuleDict({
            t: nn.Linear(cfg.d_model + d_task[t], cfg.d_model) for t in TASKS
        })
        self.adapters = nn.ModuleDict({
            t: ResidualAdapter(cfg.d_model, cfg.adapter_bottleneck, cfg.dropout) for t in TASKS
        })
        self.router = RiskRouter(cfg.d_model)
        self.quantile_heads = nn.ModuleDict({
            t: MonotoneQuantileHead(cfg.d_model, cfg.n_quantiles, t) for t in TASKS
        })
        self.risk_head = nn.Linear(cfg.d_model, 1)
        self.diff_cond_proj = nn.Linear(cfg.d_model + 3 + 1, cfg.d_model)
        self.diffusion = RankDiffusion(cfg)

    def encode(self, batch: ForecastBatch) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        hist = torch.cat([batch.y_hist, batch.x_obs_hist], dim=-1)
        memory = self.encoder(self.pos(self.input_proj(hist)))

        b = hist.size(0)
        lead_ids = torch.arange(self.cfg.horizon, device=hist.device).unsqueeze(0).expand(b, -1)
        query = self.lead_embed(lead_ids) + self.nwp_proj(batch.x_nwp_future)
        context, _ = self.cross_attn(query, memory, memory)

        task_states = {}
        for t in TASKS:
            x = torch.cat([context, batch.x_task_future[t]], dim=-1)
            task_states[t] = self.adapters[t](self.task_proj[t](x))
        return task_states, context

    def forward(self, batch: ForecastBatch) -> Dict[str, torch.Tensor]:
        task_states, context = self.encode(batch)
        routed = self.router(task_states, context)
        caps = batch.capacities

        q = []
        for i, t in enumerate(TASKS):
            cap_i = None if caps is None else caps[..., i]
            daylight = batch.pv_daylight if t == "pv" else None
            q.append(self.quantile_heads[t](routed[t], capacity=cap_i, daylight=daylight))
        quantiles = torch.stack(q, dim=2)
        logits = self.risk_head(routed["risk"]).squeeze(-1)
        pi = torch.sigmoid(logits / self.cfg.risk_temperature)
        cond = self.make_diffusion_condition(routed["risk"], quantiles, pi)
        return {"quantiles": quantiles, "risk_prob": pi, "risk_logits": logits, "cond": cond, "routed": routed}

    def make_diffusion_condition(
        self, risk_state: torch.Tensor, quantiles: torch.Tensor, risk_prob: torch.Tensor
    ) -> torch.Tensor:
        q_mid = quantiles.mean(dim=-1)
        return self.diff_cond_proj(torch.cat([risk_state, q_mid, risk_prob.unsqueeze(-1)], dim=-1))

    def set_train_stage(self, stage: int) -> None:
        for p in self.parameters():
            p.requires_grad = False
        if stage == 1:
            modules = [self.input_proj, self.encoder, self.cross_attn, self.task_proj,
                       self.adapters, self.router, self.quantile_heads, self.risk_head,
                       self.lead_embed, self.nwp_proj, self.diff_cond_proj]
        elif stage == 2:
            modules = [self.diffusion]
        elif stage == 3:
            modules = [self.adapters, self.router, self.quantile_heads, self.risk_head,
                       self.diff_cond_proj, self.diffusion.denoiser.out]
        else:
            raise ValueError("stage must be 1, 2, or 3")
        for m in modules:
            for p in m.parameters():
                p.requires_grad = True
