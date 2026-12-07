import numpy as np
import pandas as pd
import pytest

from bess_trading import (
    BacktestConfig,
    BatteryParams,
    LagBlendForecaster,
    LinearThroughputDegradation,
    NoDegradation,
    PerfectForesight,
    SOHForecasterDegradation,
    optimize_schedule,
    run_perfect_foresight,
    run_rolling_backtest,
)
from bess_trading.core.degradation import EmpiricalFadeDegradation, rainflow
from bess_trading.core.metrics import regret_decomposition
from bess_trading.core.timeutils import market_dates, period_hours
from bess_trading.data import synthetic_day_ahead_prices, to_quarter_hour_grid

P = BatteryParams()


def _series(vals, start="2025-11-03 23:00"):
    idx = pd.date_range(start, periods=len(vals), freq="15min", tz="UTC")
    return pd.Series(np.asarray(vals, dtype=float), index=idx)


# ------------------------------------------------------------------ optimizer
def test_buy_low_sell_high_and_physics():
    pr = _series([10] * 8 + [100] * 8)
    s, obj = optimize_schedule(pr, P, soc0_mwh=0.1, usable_energy_mwh=2.0, terminal_soc_mwh=0.1)
    assert s["p_charge_mw"].iloc[:8].sum() > 0 and s["p_discharge_mw"].iloc[8:].sum() > 0
    assert s["p_discharge_mw"].iloc[:8].sum() == 0 and s["p_charge_mw"].iloc[8:].sum() == 0
    lo, hi = P.soc_min * 2, P.soc_max * 2
    assert (s["soc_mwh"] >= lo - 1e-6).all() and (s["soc_mwh"] <= hi + 1e-6).all()
    assert (s[["p_charge_mw", "p_discharge_mw"]] <= P.power_mw + 1e-6).all().all()
    # energy balance
    dt = 0.25
    e_in = (s.p_charge_mw * dt).sum() * P.eta_charge
    e_out = (s.p_discharge_mw * dt).sum() / P.eta_discharge
    assert abs((0.1 + e_in - e_out) - s.soc_mwh.iloc[-1]) < 1e-6
    rev = (s.price_eur_mwh * s.net_mw * dt).sum()
    assert abs(rev - obj) < 1e-4


def test_no_trade_when_spread_below_losses_or_deg_cost():
    pr = _series([50] * 8 + [54] * 8)  # 8% spread < ~10% round-trip loss
    s, _ = optimize_schedule(pr, P, 1.0, 2.0)
    assert s["p_charge_mw"].sum() == 0
    pr = _series([10] * 8 + [100] * 8)
    s, _ = optimize_schedule(pr, P, 1.0, 2.0, deg_cost_eur_mwh=200)
    assert s["p_discharge_mw"].sum() < 1e-6


def test_prevent_simultaneous_with_negative_prices():
    pr = _series([-50] * 8)
    s_lp, _ = optimize_schedule(pr, P, 1.0, 2.0)
    s_mi, _ = optimize_schedule(pr, P, 1.0, 2.0, prevent_simultaneous=True)
    assert ((s_mi.p_charge_mw > 1e-6) & (s_mi.p_discharge_mw > 1e-6)).sum() == 0
    assert ((s_lp.p_charge_mw > 1e-6) & (s_lp.p_discharge_mw > 1e-6)).sum() > 0  # LP burns energy


def test_hourly_blocks_enforced():
    rng = np.random.default_rng(1)
    pr = _series(rng.normal(60, 30, 16))
    blocks = pr.index.floor("h").asi8
    s, _ = optimize_schedule(pr, P, 1.0, 2.0, block_ids=blocks)
    for _, g in s.groupby(pr.index.floor("h")):
        assert np.ptp(g.p_charge_mw) < 1e-6 and np.ptp(g.p_discharge_mw) < 1e-6


# ------------------------------------------------------------------ data/time
def test_period_hours_unit_safe():
    idx = pd.date_range("2025-01-01", periods=5, freq="15min", tz="UTC")
    assert np.allclose(period_hours(idx), 0.25)
    assert np.allclose(period_hours(idx.as_unit("s")), 0.25)


def test_dst_days_and_grid():
    df = synthetic_day_ahead_prices("2025-03-28", "2025-04-01")
    counts = pd.Series(market_dates(df.index)).value_counts()
    assert counts[pd.Timestamp("2025-03-30").date()] == 92
    raw = pd.Series([1.0, 2.0, 3.0], index=pd.date_range("2025-01-01", periods=3, freq="h", tz="UTC"))
    g = to_quarter_hour_grid(raw)
    assert len(g) == 12 and (g.price_eur_mwh.iloc[:4] == 1).all() and (g.native_res_min == 60).all()


def test_rainflow_astm_example():
    cyc = rainflow([-2, 1, -3, 5, -1, 3, -4, 4, -2])
    full = [r for r, w in cyc if w == 1.0]
    halves = sorted(r for r, w in cyc if w == 0.5)
    assert full == [4.0] and halves == [3.0, 4.0, 6.0, 8.0, 8.0, 9.0]


# ------------------------------------------------------------------ backtest
@pytest.fixture(scope="module")
def prices():
    return synthetic_day_ahead_prices("2025-09-01", "2025-10-31", seed=3)


def test_no_lookahead(prices):
    """Perturbing prices after day k must not change any decision up to day k."""
    cfg = BacktestConfig(start="2025-09-10", end="2025-09-20")
    fc = LagBlendForecaster({1: 0.5, 7: 0.5})
    base = run_rolling_backtest(prices, P, fc, config=cfg)
    cut = pd.Timestamp("2025-09-15", tz="Europe/Oslo").tz_convert("UTC")
    pert = prices.copy()
    pert.loc[pert.index >= cut, "price_eur_mwh"] *= -3.0
    alt = run_rolling_backtest(pert, P, fc, config=cfg)
    k = pd.Timestamp("2025-09-14").date()
    a = base.dispatch.loc[market_dates(base.dispatch.index) <= k, "net_mw"]
    b = alt.dispatch.loc[market_dates(alt.dispatch.index) <= k, "net_mw"]
    assert np.allclose(a.to_numpy(), b.to_numpy())
    # ...and the perturbation does change later decisions (the test is not vacuous)
    a2 = base.dispatch.loc[market_dates(base.dispatch.index) > k, "net_mw"]
    b2 = alt.dispatch.loc[market_dates(alt.dispatch.index) > k, "net_mw"]
    assert not np.allclose(a2.to_numpy(), b2.to_numpy())


def test_bound_ordering(prices):
    cfg = BacktestConfig(start="2025-09-10", end="2025-10-20", horizon_days=1)
    full = run_perfect_foresight(prices, P, config=cfg)
    roll = run_rolling_backtest(prices, P, PerfectForesight(), config=cfg)
    pers = run_rolling_backtest(prices, P, LagBlendForecaster({1: 1}), config=cfg)
    dec = regret_decomposition(full, roll, pers)
    assert dec.horizon_loss_eur >= -1e-6 and dec.forecast_loss_eur >= -1e-6
    assert full.daily.revenue_energy_eur.sum() >= roll.daily.revenue_energy_eur.sum() - 1e-6


def test_degradation_feedback_and_planner_eval_split(prices):
    cfg = BacktestConfig(start="2025-09-10", end="2025-10-10")
    fc = LagBlendForecaster({1: 1})
    lin = LinearThroughputDegradation(cycle_life_efc=500)  # exaggerated to see fade
    a = run_rolling_backtest(
        prices, P, fc, planner_degradation=NoDegradation(), evaluator_degradation=lin, config=cfg
    )
    b = run_rolling_backtest(prices, P, fc, planner_degradation=lin, evaluator_degradation=lin, config=cfg)
    assert a.daily.soh_end.is_monotonic_decreasing
    assert b.daily.efc.sum() < a.daily.efc.sum()  # cost-aware planner cycles less
    assert b.daily.net_eur.sum() > a.daily.net_eur.sum()  # and wins net of ageing


def test_soh_adapter_and_commit_hook(prices):
    log = []
    lin = LinearThroughputDegradation()
    adapter = SOHForecasterDegradation(
        soh_fn=lambda st, p, day: lin.soh_after(st, p, day),
        commit_fn=lambda st, p, day, soh: log.append(soh),
    )
    cfg = BacktestConfig(start="2025-09-10", end="2025-09-16")
    r = run_rolling_backtest(
        prices,
        P,
        LagBlendForecaster({1: 1}),
        planner_degradation=adapter,
        evaluator_degradation=adapter,
        config=cfg,
    )
    assert len(log) == len(r.daily) == 7  # once per real day only
    assert abs(r.daily.planning_cost_eur_mwh.iloc[0] - lin.planning_cost_eur_per_mwh(None, P)) / 41.7 < 0.1


def test_empirical_calendar_not_charged_to_idle(prices):
    cfg = BacktestConfig(start="2025-09-10", end="2025-09-20")
    r = run_rolling_backtest(
        prices,
        P,
        LagBlendForecaster({1: 1}),
        planner_degradation=LinearThroughputDegradation(cycle_life_efc=10),
        evaluator_degradation=EmpiricalFadeDegradation(),
        config=cfg,
    )
    assert r.daily.efc.sum() < 1e-6
    assert r.daily.deg_value_eur.sum() < 1e-6 < r.daily.deg_value_total_eur.sum()
