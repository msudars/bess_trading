"""Golden regression: the standard 6-strategy comparison must not drift.

Regenerate only with `pytest --update-golden`, and state why in the commit message.
"""

import json
from pathlib import Path

import pytest

from bess_trading import (
    BacktestConfig,
    BatteryParams,
    LagBlendForecaster,
    LinearThroughputDegradation,
    NoDegradation,
    PerfectForesight,
    compare,
    run_perfect_foresight,
    run_rolling_backtest,
)
from bess_trading.core.degradation import EmpiricalFadeDegradation
from bess_trading.data import synthetic_day_ahead_prices

GOLDEN = Path(__file__).parent / "golden" / "synthetic_q1.json"
COLS = ["revenue_eur", "net_eur", "efc_total", "soh_end"]


def standard_comparison():
    prices = synthetic_day_ahead_prices("2025-01-01", "2025-03-31", seed=0, style="DK1")
    eta = 0.90**0.5
    p = BatteryParams(power_mw=1.0, energy_mwh=2.0, eta_charge=eta, eta_discharge=eta)
    cfg = BacktestConfig(horizon_days=2)
    ev = EmpiricalFadeDegradation(full_dod_cycles_to_eol=6000)
    lin = LinearThroughputDegradation(6000)
    blend = LagBlendForecaster({1: 0.5, 7: 0.5}, name="lag1+7")
    persistence = LagBlendForecaster({1: 1.0}, name="persistence")
    none = NoDegradation()
    results = [
        run_perfect_foresight(prices, p, none, ev, cfg, name="PF full | plan none"),
        run_rolling_backtest(prices, p, PerfectForesight(), none, ev, cfg, name="oracle | plan none"),
        run_rolling_backtest(prices, p, persistence, none, ev, cfg, name="persistence | plan none"),
        run_rolling_backtest(prices, p, blend, none, ev, cfg, name="lag1+7 | plan none"),
        run_rolling_backtest(prices, p, PerfectForesight(), lin, ev, cfg, name="oracle | plan linear"),
        run_rolling_backtest(prices, p, blend, lin, ev, cfg, name="lag1+7 | plan linear"),
    ]
    return compare(results)[COLS]


def test_golden_synthetic_q1(request):
    got = standard_comparison()
    if request.config.getoption("--update-golden"):
        GOLDEN.write_text(json.dumps(got.to_dict(orient="index"), indent=2) + "\n")
        pytest.skip("golden file updated")
    want = json.loads(GOLDEN.read_text())
    assert list(got.index) == list(want)
    for strat, row in want.items():
        for col, v in row.items():
            assert got.loc[strat, col] == pytest.approx(v, rel=1e-6), (strat, col)
