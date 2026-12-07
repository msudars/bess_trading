"""bess_trading: degradation-aware BESS dispatch and market backtesting.

Phase 1-2 scope: day-ahead energy arbitrage with
  * perfect-foresight upper bound (single LP over the whole window)
  * rolling-horizon backtest driven by price forecasts, with a strict
    information set (no lookahead)
  * a pluggable degradation interface separating the *planning* cost model
    (what the optimizer believes) from the *evaluation* model (ground truth
    used to age the battery and score every strategy identically).
"""

from .core.backtest import BacktestConfig, BacktestResult, run_perfect_foresight, run_rolling_backtest
from .core.battery import BatteryParams, BatteryState
from .core.degradation import (
    DegradationModel,
    LinearThroughputDegradation,
    NoDegradation,
    SOHForecasterDegradation,
)
from .core.forecast import LagBlendForecaster, PerfectForesight, PriceForecaster
from .core.metrics import compare, summarize
from .core.optimizer import optimize_schedule

__all__ = [
    "BatteryParams",
    "BatteryState",
    "DegradationModel",
    "NoDegradation",
    "LinearThroughputDegradation",
    "SOHForecasterDegradation",
    "PriceForecaster",
    "LagBlendForecaster",
    "PerfectForesight",
    "optimize_schedule",
    "BacktestConfig",
    "BacktestResult",
    "run_rolling_backtest",
    "run_perfect_foresight",
    "summarize",
    "compare",
]
