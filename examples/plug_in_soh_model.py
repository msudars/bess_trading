"""How to plug an SOH forecaster into the backtester.

Replace `MySOHModel.predict_delta_soh` with a call to your trained model
(e.g. one that forward-predicts SOH from usage features). The rest stays the same.

Run:  python examples/plug_in_soh_model.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bess_trading import (
    BacktestConfig,
    BatteryParams,
    LagBlendForecaster,
    LinearThroughputDegradation,
    NoDegradation,
    SOHForecasterDegradation,
    compare,
    run_rolling_backtest,
)
from bess_trading.core.timeutils import period_hours
from bess_trading.data import synthetic_day_ahead_prices


class MySOHModel:
    """Stand-in for a learned model. It keeps a usage history, appended only in `commit`."""

    def __init__(self):
        self.history: list[dict] = []  # one row of daily usage features per real day

    @staticmethod
    def features(state, params, day: pd.DataFrame) -> dict:
        dt = period_hours(day.index)
        e = state.usable_energy_mwh(params)
        soc = np.concatenate([[state.soc_mwh / e], day["soc_frac"].to_numpy()])
        return {
            "efc": float((day["p_discharge_mw"] * dt).sum()) / params.energy_mwh,
            "mean_soc": float(soc.mean()),
            "time_above_90": float((soc > 0.9).mean()),
            "max_c_rate": float(day[["p_charge_mw", "p_discharge_mw"]].to_numpy().max()) / params.energy_mwh,
            "age_days": state.age_days,
        }

    def predict_delta_soh(self, feats: dict, history: list[dict]) -> float:
        # >>> replace with your model, e.g. model.predict(build_input(history + [feats])) <<<
        cal = 2.0e-5 * (1 + 1.5 * feats["time_above_90"]) * (1 + 1.0 * (feats["mean_soc"] - 0.5))
        cyc = 3.3e-5 * feats["efc"] * (1 + 0.5 * feats["max_c_rate"])
        return cal + cyc

    # --- the two callables the adapter needs --------------------------------
    def soh_fn(self, state, params, day) -> float:  # pure: no mutation
        return state.soh - self.predict_delta_soh(self.features(state, params, day), self.history)

    def commit(self, state, params, day, soh_new) -> None:  # real days only
        self.history.append(self.features(state, params, day) | {"soh": soh_new})


def main():
    prices = synthetic_day_ahead_prices("2025-01-01", "2025-06-30", style="DK1")
    p = BatteryParams()
    cfg = BacktestConfig(start="2025-01-10", end="2025-06-30")
    fc = LagBlendForecaster({1: 0.5, 7: 0.5})

    results = []
    for plan_name in ["none", "linear", "model-probe"]:
        truth_model = MySOHModel()  # fresh model per strategy (each has its own history)
        truth = SOHForecasterDegradation(
            truth_model.soh_fn, commit_fn=truth_model.commit, plan_with_probe=True
        )
        planner = {"none": NoDegradation(), "linear": LinearThroughputDegradation(), "model-probe": truth}[
            plan_name
        ]
        results.append(run_rolling_backtest(prices, p, fc, planner, truth, cfg, name=f"plan={plan_name}"))

    cols = ["revenue_eur", "deg_value_eur", "net_eur", "efc_per_day", "soh_end", "capture_%"]
    print(compare(results)[cols].round(3).to_string())
    print("\nplanning cost the probe derived from the model (EUR/MWh):")
    print(results[2].daily["planning_cost_eur_mwh"].describe().round(2).to_string())


if __name__ == "__main__":
    main()
