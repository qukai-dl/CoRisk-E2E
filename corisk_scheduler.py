"""Exact two-stage CVaR microgrid dispatch with Gurobi."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass
class MicrogridParams:
    price_buy: np.ndarray
    price_sell: Optional[np.ndarray] = None
    p_buy_max: float = 1.0
    p_sell_max: float = 1.0
    p_ch_max: float = 0.5
    p_dis_max: float = 0.5
    e_min: float = 0.0
    e_max: float = 2.0
    e0: float = 1.0
    eta_ch: float = 0.95
    eta_dis: float = 0.95
    dt: float = 1.0
    cvar_alpha: float = 0.95
    cvar_weight: float = 0.30
    mip_gap: float = 1e-4
    time_limit: int = 300

    def costs(self) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
        price_sell = self.price_sell if self.price_sell is not None else 0.85 * self.price_buy
        avg = float(np.mean(self.price_buy))
        return self.price_buy, price_sell, 20.0 * avg, 0.05 * avg, 0.01 * avg


def solve_exact_milp_dispatch(scenarios: np.ndarray, params: MicrogridParams) -> Dict[str, object]:
    """Two-stage stochastic CVaR MILP solved by Gurobi.

    scenarios: [S, H, 3] with columns load, wind, pv.
    """
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError as exc:
        raise ImportError("gurobipy is required for exact MILP dispatch.") from exc

    scenarios = np.asarray(scenarios, dtype=float)
    s_count, horizon, _ = scenarios.shape
    price_buy, price_sell, c_shed, c_curt, c_bat = params.costs()
    model = gp.Model("corisk_exact_dispatch")
    model.Params.OutputFlag = 0
    model.Params.MIPGap = params.mip_gap
    model.Params.TimeLimit = params.time_limit

    H = range(horizon)
    S = range(s_count)

    da_buy = model.addVars(H, lb=0, ub=params.p_buy_max, name="da_buy")
    da_sell = model.addVars(H, lb=0, ub=params.p_sell_max, name="da_sell")
    da_ch = model.addVars(H, lb=0, ub=params.p_ch_max, name="da_ch")
    da_dis = model.addVars(H, lb=0, ub=params.p_dis_max, name="da_dis")
    da_e = model.addVars(range(horizon + 1), lb=params.e_min, ub=params.e_max, name="da_soc")
    da_curt_w = model.addVars(H, lb=0, name="da_curt_w")
    da_curt_pv = model.addVars(H, lb=0, name="da_curt_pv")
    da_shed = model.addVars(H, lb=0, name="da_shed")
    da_u_grid = model.addVars(H, vtype=GRB.BINARY, name="da_u_grid")
    da_u_bat = model.addVars(H, vtype=GRB.BINARY, name="da_u_bat")

    buy = model.addVars(S, H, lb=0, ub=params.p_buy_max, name="buy")
    sell = model.addVars(S, H, lb=0, ub=params.p_sell_max, name="sell")
    ch = model.addVars(S, H, lb=0, ub=params.p_ch_max, name="ch")
    dis = model.addVars(S, H, lb=0, ub=params.p_dis_max, name="dis")
    e = model.addVars(S, range(horizon + 1), lb=params.e_min, ub=params.e_max, name="soc")
    curt_w = model.addVars(S, H, lb=0, name="curt_w")
    curt_pv = model.addVars(S, H, lb=0, name="curt_pv")
    shed = model.addVars(S, H, lb=0, name="shed")
    u_grid = model.addVars(S, H, vtype=GRB.BINARY, name="u_grid")
    u_bat = model.addVars(S, H, vtype=GRB.BINARY, name="u_bat")
    zeta = model.addVars(S, lb=0, name="zeta")
    eta = model.addVar(lb=-GRB.INFINITY, name="eta")

    mean_scenario = scenarios.mean(axis=0)
    model.addConstr(da_e[0] == params.e0)
    model.addConstr(da_e[horizon] == params.e0)
    for h in H:
        d0, w0, pv0 = mean_scenario[h]
        model.addConstr(da_curt_w[h] <= w0)
        model.addConstr(da_curt_pv[h] <= pv0)
        model.addConstr(da_shed[h] <= d0)
        model.addConstr(da_buy[h] <= da_u_grid[h] * params.p_buy_max)
        model.addConstr(da_sell[h] <= (1 - da_u_grid[h]) * params.p_sell_max)
        model.addConstr(da_ch[h] <= da_u_bat[h] * params.p_ch_max)
        model.addConstr(da_dis[h] <= (1 - da_u_bat[h]) * params.p_dis_max)
        model.addConstr(
            da_buy[h] - da_sell[h] + da_dis[h] - da_ch[h]
            + w0 - da_curt_w[h] + pv0 - da_curt_pv[h] + da_shed[h] == d0
        )
        model.addConstr(
            da_e[h + 1] == da_e[h]
            + params.eta_ch * da_ch[h] * params.dt
            - da_dis[h] * params.dt / params.eta_dis
        )

    scen_cost = {}
    for s in S:
        model.addConstr(e[s, 0] == params.e0)
        model.addConstr(e[s, horizon] == params.e0)
        expr = 0.0
        for h in H:
            d, w, pv = scenarios[s, h]
            model.addConstr(curt_w[s, h] <= w)
            model.addConstr(curt_pv[s, h] <= pv)
            model.addConstr(shed[s, h] <= d)
            model.addConstr(buy[s, h] <= u_grid[s, h] * params.p_buy_max)
            model.addConstr(sell[s, h] <= (1 - u_grid[s, h]) * params.p_sell_max)
            model.addConstr(ch[s, h] <= u_bat[s, h] * params.p_ch_max)
            model.addConstr(dis[s, h] <= (1 - u_bat[s, h]) * params.p_dis_max)
            model.addConstr(
                buy[s, h] - sell[s, h] + dis[s, h] - ch[s, h]
                + w - curt_w[s, h] + pv - curt_pv[s, h] + shed[s, h] == d
            )
            model.addConstr(
                e[s, h + 1] == e[s, h]
                + params.eta_ch * ch[s, h] * params.dt
                - dis[s, h] * params.dt / params.eta_dis
            )
            expr += (
                price_buy[h] * buy[s, h]
                - price_sell[h] * sell[s, h]
                + c_bat * (ch[s, h] + dis[s, h])
                + c_curt * (curt_w[s, h] + curt_pv[s, h])
                + c_shed * shed[s, h]
            ) * params.dt
        scen_cost[s] = expr
        model.addConstr(zeta[s] >= scen_cost[s] - eta)

    da_cost = gp.quicksum(
        (
            price_buy[h] * da_buy[h]
            - price_sell[h] * da_sell[h]
            + c_bat * (da_ch[h] + da_dis[h])
            + c_curt * (da_curt_w[h] + da_curt_pv[h])
            + c_shed * da_shed[h]
        ) * params.dt
        for h in H
    )
    expected_cost = gp.quicksum(scen_cost[s] for s in S) / s_count
    cvar = eta + gp.quicksum(zeta[s] for s in S) / ((1.0 - params.cvar_alpha) * s_count)
    model.setObjective(da_cost + expected_cost + params.cvar_weight * cvar, GRB.MINIMIZE)
    model.optimize()

    if model.Status not in {GRB.OPTIMAL, GRB.TIME_LIMIT, GRB.SUBOPTIMAL}:
        raise RuntimeError(f"Gurobi failed with status {model.Status}")

    return {
        "objective": float(model.ObjVal),
        "da_buy": np.array([da_buy[h].X for h in H]),
        "da_sell": np.array([da_sell[h].X for h in H]),
        "da_ch": np.array([da_ch[h].X for h in H]),
        "da_dis": np.array([da_dis[h].X for h in H]),
        "da_soc": np.array([da_e[h].X for h in range(horizon + 1)]),
        "scenario_cost": np.array([scen_cost[s].getValue() for s in S]),
        "status": int(model.Status),
    }
