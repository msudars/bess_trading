"""Backtesting: perfect-foresight bound and rolling-horizon simulation.

Rolling loop, for each delivery day D:
    1. info set     = prices with delivery date <= D-1 (known at gate closure, 12:00 CET D-1)
    2. forecast     = forecaster(info set) over days D .. D+h-1
    3. plan         = LP on forecast, with planner degradation cost at the current state
    4. commit       = day D of the plan only (a price-independent schedule)
    5. settle       = realized DA prices for D
    6. age          = evaluator degradation model -> new SOH, shrunken usable energy
    7. carry SOC/SOH to D+1

Simplifications (see README): price-taker, schedule instead of bid curve, DA only,
no intraday rebalancing or imbalance exposure, perfect execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .battery import BatteryParams, BatteryState
from .degradation import DegradationModel, NoDegradation
from .forecast import PriceForecaster
from .optimizer import optimize_schedule
from .timeutils import SDAC_15MIN_START, market_dates, period_hours


@dataclass
class BacktestConfig:
    horizon_days: int = 2  # plan D..D+h-1, commit D
    terminal_soc_frac: float | None = None  # horizon-end SOC floor (default params.soc_initial)
    prevent_simultaneous: bool = False
    enforce_hourly_blocks: bool = True  # equal power within hour for 60-min MTU periods
    warmup_days: int = 7  # history needed before the first decision
    start: str | None = None  # first delivery date (inclusive, YYYY-MM-DD)
    end: str | None = None  # last delivery date (inclusive)


@dataclass
class BacktestResult:
    name: str
    dispatch: pd.DataFrame
    daily: pd.DataFrame
    params: BatteryParams
    meta: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------
def _as_frame(prices) -> pd.DataFrame:
    if isinstance(prices, pd.Series):
        df = prices.to_frame("price_eur_mwh")
    else:
        df = prices.copy()
    if "native_res_min" not in df:
        df["native_res_min"] = np.where(df.index < SDAC_15MIN_START, 60, 15)
    if df.index.tz is None:
        raise ValueError("price index must be tz-aware (UTC)")
    df.index = df.index.tz_convert("UTC")
    return df.sort_index()


def _block_ids(df: pd.DataFrame, enforce: bool) -> np.ndarray:
    ts = df.index
    if not enforce:
        return ts.asi8
    return np.where(df["native_res_min"].to_numpy() == 60, ts.floor("h").asi8, ts.asi8)


def _select_dates(all_dates: np.ndarray, cfg: BacktestConfig) -> list:
    uniq = sorted(set(all_dates))
    first_allowed = uniq[min(cfg.warmup_days, len(uniq) - 1)]
    lo = max(pd.Timestamp(cfg.start).date(), first_allowed) if cfg.start else first_allowed
    hi = pd.Timestamp(cfg.end).date() if cfg.end else uniq[-1]
    return [d for d in uniq if lo <= d <= hi]


def _settle_and_age(
    day: pd.DataFrame, state: BatteryState, params: BatteryParams, evaluator: DegradationModel
) -> tuple[dict, BatteryState]:
    dt = period_hours(day.index)
    c, d, pr = (
        day["p_charge_mw"].to_numpy(),
        day["p_discharge_mw"].to_numpy(),
        day["price_eur_mwh"].to_numpy(),
    )
    charged, discharged = float((c * dt).sum()), float((d * dt).sum())
    energy_rev = float((pr * (d - c) * dt).sum())
    fees = charged * params.grid_fee_charge_eur_mwh + discharged * params.grid_fee_discharge_eur_mwh
    soh_new = float(evaluator.soh_after(state, params, day))
    # Calendar ageing happens whether or not we trade, so a strategy is charged only
    # for ageing BEYOND an idle day (same start state). Total ageing is logged too.
    idle = day.assign(
        p_charge_mw=0.0,
        p_discharge_mw=0.0,
        net_mw=0.0,
        soc_mwh=state.soc_mwh,
        soc_frac=state.soc_mwh / state.usable_energy_mwh(params),
    )
    soh_idle = float(evaluator.soh_after(state, params, idle))
    deg_value = params.value_of_soh_loss(max(soh_idle - soh_new, 0.0))
    deg_value_total = params.value_of_soh_loss(state.soh - soh_new)
    evaluator.on_day_committed(state, params, day, soh_new)
    efc = discharged / params.energy_mwh
    new_state = BatteryState(
        soc_mwh=float(day["soc_mwh"].iloc[-1]),
        soh=soh_new,
        cum_discharge_mwh=state.cum_discharge_mwh + discharged,
        cum_efc=state.cum_efc + efc,
        age_days=state.age_days + float(dt.sum()) / 24.0,
    )
    rec = dict(
        revenue_energy_eur=energy_rev,
        fees_eur=fees,
        deg_value_eur=deg_value,
        deg_value_total_eur=deg_value_total,
        net_eur=energy_rev - fees - deg_value,
        charged_mwh=charged,
        discharged_mwh=discharged,
        efc=efc,
        soh_start=state.soh,
        soh_end=soh_new,
    )
    return rec, new_state


# ----------------------------------------------------------------------------
def run_rolling_backtest(
    prices,
    params: BatteryParams,
    forecaster: PriceForecaster,
    planner_degradation: DegradationModel | None = None,
    evaluator_degradation: DegradationModel | None = None,
    config: BacktestConfig | None = None,
    name: str | None = None,
    initial_state: BatteryState | None = None,
    verbose: bool = False,
) -> BacktestResult:
    cfg = config or BacktestConfig()
    planner = planner_degradation or NoDegradation()
    evaluator = evaluator_degradation or NoDegradation()
    df = _as_frame(prices)
    mdates = market_dates(df.index)
    all_days = sorted(set(mdates))
    run_days = _select_dates(mdates, cfg)
    blocks_all = _block_ids(df, cfg.enforce_hourly_blocks)
    term_frac = params.soc_initial if cfg.terminal_soc_frac is None else cfg.terminal_soc_frac

    state = initial_state or BatteryState.initial(params)
    day_pos = {d: i for i, d in enumerate(all_days)}
    rows, chunks = [], []

    for D in run_days:
        i = day_pos[D]
        hz_days = all_days[i : i + cfg.horizon_days]
        hz_mask = np.isin(mdates, hz_days)
        hz = df.loc[hz_mask]
        day_mask_hz = market_dates(hz.index) == D

        if forecaster.uses_future:
            fc = hz["price_eur_mwh"]
        else:
            hist = df.loc[mdates < D, "price_eur_mwh"]  # <-- the information set
            fc = forecaster.predict(hist, hz.index)

        state = state.clipped(params)
        e = state.usable_energy_mwh(params)
        cost = float(planner.planning_cost_eur_per_mwh(state, params))
        sched, _ = optimize_schedule(
            fc,
            params,
            state.soc_mwh,
            e,
            deg_cost_eur_mwh=cost,
            terminal_soc_mwh=term_frac * e,
            block_ids=blocks_all[hz_mask],
            prevent_simultaneous=cfg.prevent_simultaneous,
        )
        day = sched.loc[day_mask_hz].copy()
        day["forecast_eur_mwh"] = day["price_eur_mwh"]
        day["price_eur_mwh"] = hz.loc[day_mask_hz, "price_eur_mwh"].to_numpy()

        dt = period_hours(day.index)
        planned = float((day["forecast_eur_mwh"] * day["net_mw"] * dt).sum())
        rec, state = _settle_and_age(day, state, params, evaluator)
        rec.update(
            date=D,
            planned_revenue_eur=planned,
            planning_cost_eur_mwh=cost,
            mae_forecast=float((day["forecast_eur_mwh"] - day["price_eur_mwh"]).abs().mean()),
            soc_end_frac=float(day["soc_frac"].iloc[-1]),
        )
        rows.append(rec)
        chunks.append(day)
        if verbose and len(rows) % 30 == 0:
            print(f"  {D}  cum net = {sum(r['net_eur'] for r in rows):,.0f} EUR  SOH = {state.soh:.4f}")

    daily = pd.DataFrame(rows).set_index("date")
    dispatch = pd.concat(chunks)
    return BacktestResult(
        name=name or f"rolling[{forecaster.name}|plan={planner.name}]",
        dispatch=dispatch,
        daily=daily,
        params=params,
        meta=dict(
            forecaster=forecaster.name,
            planner=planner.name,
            evaluator=evaluator.name,
            horizon_days=cfg.horizon_days,
            final_state=state,
        ),
    )


def run_perfect_foresight(
    prices,
    params: BatteryParams,
    planner_degradation: DegradationModel | None = None,
    evaluator_degradation: DegradationModel | None = None,
    config: BacktestConfig | None = None,
    name: str = "perfect_foresight_full",
) -> BacktestResult:
    """One LP over the whole window with realized prices: an upper bound.

    Caveat: the LP is solved at the initial SOH with a constant planning cost, so it
    ignores capacity fade inside the window. Over multi-year windows with heavy
    fade, use the rolling oracle (`PerfectForesight` forecaster) as the benchmark.
    If SOH shrinks the SOC window below the planned trajectory, evaluation still
    runs, but the bound is optimistic.
    """
    cfg = config or BacktestConfig()
    planner = planner_degradation or NoDegradation()
    evaluator = evaluator_degradation or NoDegradation()
    df = _as_frame(prices)
    mdates = market_dates(df.index)
    run_days = _select_dates(mdates, cfg)
    mask = np.isin(mdates, run_days)
    win = df.loc[mask]
    state = BatteryState.initial(params)
    e = state.usable_energy_mwh(params)
    term_frac = params.soc_initial if cfg.terminal_soc_frac is None else cfg.terminal_soc_frac
    sched, _ = optimize_schedule(
        win["price_eur_mwh"],
        params,
        state.soc_mwh,
        e,
        deg_cost_eur_mwh=float(planner.planning_cost_eur_per_mwh(state, params)),
        terminal_soc_mwh=term_frac * e,
        block_ids=_block_ids(win, cfg.enforce_hourly_blocks),
        prevent_simultaneous=cfg.prevent_simultaneous,
    )
    sched["forecast_eur_mwh"] = sched["price_eur_mwh"]
    rows = []
    wdates = market_dates(sched.index)
    for D in run_days:
        day = sched.loc[wdates == D]
        rec, state = _settle_and_age(day, state, params, evaluator)
        rec.update(
            date=D,
            planned_revenue_eur=rec["revenue_energy_eur"],
            planning_cost_eur_mwh=np.nan,
            mae_forecast=0.0,
            soc_end_frac=float(day["soc_frac"].iloc[-1]),
        )
        rows.append(rec)
    daily = pd.DataFrame(rows).set_index("date")
    return BacktestResult(
        name=name,
        dispatch=sched,
        daily=daily,
        params=params,
        meta=dict(
            forecaster="oracle_full", planner=planner.name, evaluator=evaluator.name, final_state=state
        ),
    )
