"""Day-ahead arbitrage dispatch as an LP (MILP if simultaneous charge/discharge is forbidden).

Decision variables per period t (length dt_t hours):
    c_t >= 0  charge power (MW, grid side)
    d_t >= 0  discharge power (MW, grid side)
    s_t       end-of-period stored energy (MWh)

    s_t = s_{t-1} + eta_c * c_t * dt_t - d_t * dt_t / eta_d
    soc_min*E <= s_t <= soc_max*E,   c_t, d_t <= P
    s_T >= terminal target (stops the planner from emptying the battery at horizon end)

Objective (maximise):
    sum_t dt_t * [ price_t * (d_t - c_t)  - fee_c * c_t - fee_d * d_t - deg_cost * d_t ]

Notes
* Negative prices: an LP may charge and discharge at the same time to burn
  energy through losses, which can be profitable on paper but often isn't
  physically allowed. Set `prevent_simultaneous=True` to add binaries (HiGHS MILP).
* Hourly blocks: before 2025-10-01 the day-ahead product was hourly. With
  `block_ids`, all quarters sharing an id must have equal c and d.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd

from .battery import BatteryParams
from .timeutils import period_hours


def optimize_schedule(
    prices: pd.Series,
    params: BatteryParams,
    soc0_mwh: float,
    usable_energy_mwh: float,
    deg_cost_eur_mwh: float = 0.0,
    terminal_soc_mwh: float | None = None,
    block_ids: np.ndarray | None = None,
    prevent_simultaneous: bool = False,
    solver: str = "HIGHS",
) -> tuple[pd.DataFrame, float]:
    """Return (schedule DataFrame, objective value in EUR at the given prices)."""
    p = prices.to_numpy(dtype=float)
    if np.isnan(p).any():
        raise ValueError("prices contain NaN")
    T = len(p)
    dt = period_hours(prices.index)
    lo, hi = params.soc_min * usable_energy_mwh, params.soc_max * usable_energy_mwh
    soc0 = float(np.clip(soc0_mwh, lo, hi))
    if terminal_soc_mwh is None:
        terminal_soc_mwh = soc0
    terminal_soc_mwh = float(np.clip(terminal_soc_mwh, lo, hi))

    c = cp.Variable(T, nonneg=True)
    d = cp.Variable(T, nonneg=True)
    s = cp.Variable(T)

    cons = [c <= params.power_mw, d <= params.power_mw, s >= lo, s <= hi]
    inflow = params.eta_charge * cp.multiply(c, dt) - cp.multiply(d, dt) / params.eta_discharge
    cons += [s[0] == soc0 + inflow[0]]
    if T > 1:
        cons += [s[1:] == s[:-1] + inflow[1:]]
    cons += [s[T - 1] >= terminal_soc_mwh]

    if block_ids is not None:
        b = np.asarray(block_ids)
        same = np.where(b[1:] == b[:-1])[0]
        if len(same):
            cons += [c[same + 1] == c[same], d[same + 1] == d[same]]

    if prevent_simultaneous:
        u = cp.Variable(T, boolean=True)
        cons += [c <= params.power_mw * u, d <= params.power_mw * (1 - u)]

    margin_d = p - params.grid_fee_discharge_eur_mwh - deg_cost_eur_mwh
    margin_c = p + params.grid_fee_charge_eur_mwh
    obj = cp.Maximize(cp.sum(cp.multiply(dt * margin_d, d) - cp.multiply(dt * margin_c, c)))
    prob = cp.Problem(obj, cons)
    prob.solve(solver=solver)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"dispatch problem status: {prob.status}")

    cv = np.maximum(c.value, 0.0)
    dv = np.maximum(d.value, 0.0)
    # tidy solver noise
    cv[cv < 1e-7] = 0.0
    dv[dv < 1e-7] = 0.0
    sv = soc0 + np.cumsum(params.eta_charge * cv * dt - dv * dt / params.eta_discharge)
    sched = pd.DataFrame(
        {
            "price_eur_mwh": p,
            "p_charge_mw": cv,
            "p_discharge_mw": dv,
            "net_mw": dv - cv,
            "soc_mwh": sv,
            "soc_frac": sv / usable_energy_mwh,
        },
        index=prices.index,
    )
    return sched, float(prob.value)
