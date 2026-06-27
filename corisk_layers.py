"""Neural building blocks used by CoRisk-E2E."""

from __future__ import annotations

from typing import Dict, Optional

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from corisk_config import TASKS


class PositionalEncoding(nn.Module):
    def __init__(self, max_len: int, d_model: int):
        super().__init__()
        pos = torch.arange(max_len).float().unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class ResidualAdapter(nn.Module):
    def __init__(self, d_model: int, bottleneck: int, dropout: float):
        super().__init__()
        self.down = nn.Linear(d_model, bottleneck)
        self.up = nn.Linear(bottleneck, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.up(self.dropout(F.gelu(self.down(x))))
        return self.norm(x + z)


class RiskRouter(nn.Module):
    """Sparse load/wind/PV <-> risk routing."""

    def __init__(self, d_model: int):
        super().__init__()
        self.to_risk_score = nn.ModuleDict({t: nn.Linear(2 * d_model, 1) for t in TASKS})
        self.to_risk_msg = nn.ModuleDict({t: nn.Linear(d_model, d_model, bias=False) for t in TASKS})
        self.risk_mlp = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.risk_norm = nn.LayerNorm(d_model)
        self.feedback_gate = nn.ModuleDict({t: nn.Linear(3 * d_model, d_model) for t in TASKS})
        self.feedback_msg = nn.ModuleDict({t: nn.Linear(d_model, d_model, bias=False) for t in TASKS})
        self.task_norm = nn.ModuleDict({t: nn.LayerNorm(d_model) for t in TASKS})

    def forward(
        self, task_states: Dict[str, torch.Tensor], context: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        scores = []
        messages = []
        for t in TASKS:
            scores.append(self.to_risk_score[t](torch.cat([task_states[t], context], dim=-1)))
            messages.append(self.to_risk_msg[t](task_states[t]))
        alpha = torch.softmax(torch.cat(scores, dim=-1), dim=-1)
        msg = sum(alpha[..., i : i + 1] * messages[i] for i in range(3))
        risk_state = self.risk_norm(self.risk_mlp(torch.cat([msg, context], dim=-1)))

        routed = {"risk": risk_state}
        for t in TASKS:
            gate = torch.sigmoid(self.feedback_gate[t](torch.cat([task_states[t], risk_state, context], dim=-1)))
            routed[t] = self.task_norm[t](task_states[t] + gate * self.feedback_msg[t](risk_state))
        return routed


class MonotoneQuantileHead(nn.Module):
    """Non-crossing quantile head with support maps."""

    def __init__(self, d_model: int, n_quantiles: int, task: str):
        super().__init__()
        self.task = task
        self.base = nn.Linear(d_model, 1)
        self.increments = nn.Linear(d_model, n_quantiles - 1)

    def forward(
        self,
        z: torch.Tensor,
        capacity: Optional[torch.Tensor] = None,
        daylight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        base = self.base(z)
        inc = F.softplus(self.increments(z))
        raw = torch.cat([base, base + torch.cumsum(inc, dim=-1)], dim=-1)

        if self.task == "load":
            q = F.softplus(raw)
            if capacity is not None:
                q = torch.minimum(q, capacity.unsqueeze(-1))
        else:
            cap = 1.0 if capacity is None else capacity.unsqueeze(-1)
            q = cap * torch.sigmoid(raw)
            if self.task == "pv" and daylight is not None:
                q = q * daylight.unsqueeze(-1)
        return q
