"""Degradation models: the slot where an SOH forecaster plugs in.

Each model plays two roles, which the backtester keeps separate:

1. **Planning** - `planning_cost_eur_per_mwh(state, params)`: a *linear* marginal
   cost per MWh discharged that the optimizer subtracts from revenue. Linear keeps
   the dispatch problem an LP. It may depend on the current state (SOH, age, ...),
   so it can change from day to day.

2. **Evaluation** - `soh_after(state, params, day)`: the realized SOH after one
   delivery day has been executed. The backtester uses ONE evaluation model for
   every strategy, so strategies planned with different cost models are scored
   against the same "true" ageing.

Strategies are charged only for ageing beyond an idle day (`soh_after` on a
zero-power day from the same state), because calendar ageing happens anyway.
So `soh_after` is called twice per simulated day and must be side-effect free,
or able to tell hypothetical calls apart (see SOHForecasterDegradation).

Your SOH forecaster goes into the evaluation role. Through `SOHForecasterDegradation`
it can also produce a planning cost by finite-difference probing.

The `day` DataFrame passed to `soh_after` has a UTC 15-min index and columns:
    price_eur_mwh, p_charge_mw, p_discharge_mw, net_mw, soc_mwh (end of period),
    soc_frac (end-of-period SOC / usable energy)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
import pandas as pd

from .battery import BatteryParams, BatteryState
from .timeutils import period_hours


class DegradationModel(ABC):
    name: str = "base"

    def planning_cost_eur_per_mwh(self, state: BatteryState, params: BatteryParams) -> float:
        return 0.0

    @abstractmethod
    def soh_after(self, state: BatteryState, params: BatteryParams, day: pd.DataFrame) -> float:
        """SOH after executing `day` from `state`. Must not change internal state."""

    def on_day_committed(
        self, state: BatteryState, params: BatteryParams, day: pd.DataFrame, soh_new: float
    ) -> None:
        """Called once per REAL delivery day, after settlement. A stateful model
        (e.g. one that keeps a usage-feature history) updates itself here."""
        return None

    # ------------------------------------------------------------------ helpers
    def probe_marginal_cost(self, state: BatteryState, params: BatteryParams) -> float:
        """Turn any `soh_after` into a linear EUR/MWh-discharged cost.

        Compares one full cycle (soc_min -> soc_max -> soc_min) against an idle day
        at the same start state and divides the extra SOH loss, valued with
        `params.value_of_soh_loss`, by the energy discharged.
        """
        cyc, idle = _probe_days(state, params)
        soh_cyc = self.soh_after(state, params, cyc)
        soh_idle = self.soh_after(state, params, idle)
        discharged = float((cyc["p_discharge_mw"] * period_hours(cyc.index)).sum())
        extra_loss = max(soh_idle - soh_cyc, 0.0)
        return params.value_of_soh_loss(extra_loss) / discharged if discharged > 0 else 0.0


# ---------------------------------------------------------------------- models
class NoDegradation(DegradationModel):
    name = "none"

    def soh_after(self, state, params, day):
        return state.soh


class LinearThroughputDegradation(DegradationModel):
    """SOH falls linearly with discharged energy: EOL after `cycle_life_efc` full cycles.

    Implied marginal cost = replacement_cost_per_MWh / cycle_life (EUR per MWh discharged),
    e.g. 250 kEUR/MWh / 6000 cycles ~= 41.7 EUR/MWh. `cost_multiplier` scales only
    the planning cost, so you can sweep how conservative the planner is while the
    ageing physics stays the same.
    """

    name = "linear"

    def __init__(self, cycle_life_efc: float = 6000.0, cost_multiplier: float = 1.0):
        self.cycle_life_efc = cycle_life_efc
        self.cost_multiplier = cost_multiplier

    def planning_cost_eur_per_mwh(self, state, params):
        return self.cost_multiplier * params.replacement_cost_eur_per_mwh / self.cycle_life_efc

    def soh_after(self, state, params, day):
        discharged = float((day["p_discharge_mw"] * period_hours(day.index)).sum())
        efc = discharged / params.energy_mwh
        return state.soh - (1.0 - params.eol_soh) * efc / self.cycle_life_efc


class EmpiricalFadeDegradation(DegradationModel):
    """Calendar (sqrt-time) + cycle (rainflow, DoD^k) fade. ILLUSTRATIVE coefficients.

    This stands in as a non-linear "truth" model until a real SOH forecaster is
    plugged in. It shows how a linear planning cost and non-linear ageing
    diverge: with k > 1, shallow cycles do less damage per MWh than deep ones.

    Rainflow is applied per day on the SOC trajectory. Each day's leftover half
    cycles are counted as halves (a standard simplification).
    """

    name = "empirical"

    def __init__(
        self,
        full_dod_cycles_to_eol: float = 6000.0,
        dod_exponent: float = 1.5,
        calendar_loss_10y: float = 0.06,
    ):
        self.n_full = full_dod_cycles_to_eol
        self.k = dod_exponent
        self.a_cal = calendar_loss_10y / np.sqrt(3650.0)

    def soh_after(self, state, params, day):
        days = len(day) * float(period_hours(day.index).mean()) / 24.0
        cal = self.a_cal * (np.sqrt(state.age_days + days) - np.sqrt(state.age_days))
        soc0 = state.soc_mwh / state.usable_energy_mwh(params)
        soc = np.concatenate([[soc0], day["soc_frac"].to_numpy()])
        damage_per_full = (1.0 - params.eol_soh) / self.n_full
        cyc = sum(w * (d**self.k) for d, w in rainflow(soc)) * damage_per_full
        return state.soh - cal - cyc

    def planning_cost_eur_per_mwh(self, state, params):
        return self.probe_marginal_cost(state, params)


class SOHForecasterDegradation(DegradationModel):
    """Adapter for an external SOH model (e.g. an ML forecaster).

    Parameters
    ----------
    soh_fn : callable(state, params, day_df) -> float
        Returns SOH after executing `day_df` from `state`. Pure: no side effects.
    commit_fn : callable(state, params, day_df, soh_new) -> None, optional
        Called once per real delivery day, in chronological order. Use it to
        update a usage-history buffer that `soh_fn` reads.
    plan_with_probe : bool
        If True, the planning cost is re-estimated each day by probing `soh_fn`
        (one cycle vs idle), so the optimizer's cost follows the model's current
        view of marginal damage.
    probe_every_days : int
        Re-probe frequency, if probing is expensive.

    Note: the backtester calls `soh_fn` on hypothetical days as well as the real one
    (an idle baseline every day, and probe days for the planning cost). So keep
    `soh_fn` a pure function of (state, params, day): carry usage history in
    `state` or rebuild it from the day profile, and don't mutate a buffer inside it.
    """

    name = "soh_forecaster"

    def __init__(
        self,
        soh_fn: Callable,
        plan_with_probe: bool = True,
        probe_every_days: int = 7,
        commit_fn: Callable | None = None,
    ):
        self.soh_fn = soh_fn
        self.commit_fn = commit_fn
        self.plan_with_probe = plan_with_probe
        self.probe_every_days = probe_every_days
        self._cached: tuple[float, float] | None = None  # (age_days, cost)

    def soh_after(self, state, params, day):
        return float(self.soh_fn(state, params, day))

    def on_day_committed(self, state, params, day, soh_new):
        if self.commit_fn is not None:
            self.commit_fn(state, params, day, soh_new)

    def planning_cost_eur_per_mwh(self, state, params):
        if not self.plan_with_probe:
            return 0.0
        if self._cached is None or state.age_days - self._cached[0] >= self.probe_every_days:
            self._cached = (state.age_days, self.probe_marginal_cost(state, params))
        return self._cached[1]


# --------------------------------------------------------------------- helpers
def rainflow(series: np.ndarray) -> list[tuple[float, float]]:
    """Rainflow cycle counting (ASTM E1049 three-point). Returns [(range, weight)], weight 1 or 0.5."""
    x = np.asarray(series, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return []
    # turning points
    dx = np.diff(x)
    keep = [0]
    for i in range(1, len(x) - 1):
        if dx[i - 1] * dx[i] < 0:
            keep.append(i)
    keep.append(len(x) - 1)
    tp = x[keep]
    out: list[tuple[float, float]] = []
    stack: list[float] = []
    for v in tp:
        stack.append(v)
        while len(stack) >= 3:
            r1 = abs(stack[-2] - stack[-3])
            r2 = abs(stack[-1] - stack[-2])
            if r2 < r1:
                break
            if len(stack) == 3:
                out.append((r1, 0.5))
                stack.pop(0)
            else:
                out.append((r1, 1.0))
                last = stack.pop()
                stack.pop()
                stack.pop()
                stack.append(last)
    for a, b in zip(stack[:-1], stack[1:]):
        out.append((abs(b - a), 0.5))
    return [(r, w) for r, w in out if r > 0]


def _probe_days(state: BatteryState, p: BatteryParams) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A one-full-cycle day (start -> soc_min -> soc_max -> soc_min) and an idle day."""
    idx = pd.date_range("2030-01-07 23:00", periods=96, freq="15min", tz="UTC")  # a non-DST CET day
    dt = 0.25
    e = state.usable_energy_mwh(p)
    lo, hi = p.soc_min * e, p.soc_max * e
    targets = [lo, hi, lo]
    soc, i = state.soc_mwh, 0
    pch, pdis, socs = np.zeros(96), np.zeros(96), np.zeros(96)
    for t in range(96):
        while i < len(targets) and abs(soc - targets[i]) < 1e-9:
            i += 1
        if i < len(targets):
            if soc > targets[i]:
                d = min(p.power_mw, (soc - targets[i]) * p.eta_discharge / dt)
                pdis[t] = d
                soc -= d * dt / p.eta_discharge
            else:
                c = min(p.power_mw, (targets[i] - soc) / (p.eta_charge * dt))
                pch[t] = c
                soc += c * p.eta_charge * dt
        socs[t] = soc
    cyc = pd.DataFrame(
        {
            "price_eur_mwh": 0.0,
            "p_charge_mw": pch,
            "p_discharge_mw": pdis,
            "net_mw": pdis - pch,
            "soc_mwh": socs,
            "soc_frac": socs / e,
        },
        index=idx,
    )
    idle = cyc.assign(
        p_charge_mw=0.0, p_discharge_mw=0.0, net_mw=0.0, soc_mwh=state.soc_mwh, soc_frac=state.soc_mwh / e
    )
    return cyc, idle
