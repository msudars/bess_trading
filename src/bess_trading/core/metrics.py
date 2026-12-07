"""Summary metrics and strategy comparison."""

from __future__ import annotations

import pandas as pd

from .backtest import BacktestResult


def summarize(res: BacktestResult) -> dict:
    d = res.daily
    p = res.params
    n_days = len(d)
    years = n_days / 365.25
    dis = d["discharged_mwh"].sum()
    rev = d["revenue_energy_eur"].sum()
    out = {
        "strategy": res.name,
        "days": n_days,
        "revenue_eur": rev,
        "fees_eur": d["fees_eur"].sum(),
        "deg_value_eur": d["deg_value_eur"].sum(),  # ageing beyond idle (charged to strategy)
        "deg_value_total_eur": d["deg_value_total_eur"].sum(),  # incl. calendar ageing
        "net_eur": d["net_eur"].sum(),
        "net_eur_per_mw_year": d["net_eur"].sum() / p.power_mw / years if years else float("nan"),
        "efc_total": d["efc"].sum(),
        "efc_per_day": d["efc"].mean(),
        "revenue_per_mwh_discharged": rev / dis if dis else float("nan"),
        "soh_end": d["soh_end"].iloc[-1],
        "forecast_mae": d["mae_forecast"].mean(),
        "planned_minus_realized_eur": (d["planned_revenue_eur"] - d["revenue_energy_eur"]).sum(),
    }
    return out


def compare(results: list[BacktestResult], benchmark: str | None = None) -> pd.DataFrame:
    """Table of summaries; `capture_%` is net revenue relative to `benchmark` (default: first result)."""
    tab = pd.DataFrame([summarize(r) for r in results]).set_index("strategy")
    ref = benchmark or tab.index[0]
    ref_net = tab.loc[ref, "net_eur"]
    tab["capture_%"] = 100 * tab["net_eur"] / ref_net if ref_net > 0 else float("nan")
    return tab


def regret_decomposition(
    full_pf: BacktestResult, rolling_oracle: BacktestResult, rolling_forecast: BacktestResult
) -> pd.Series:
    """Split the gap to the perfect-foresight bound into a horizon part and a forecast part.

    horizon_loss  = PF(full window) - PF(rolling, h days)  -> cost of myopia / terminal SOC rule
    forecast_loss = PF(rolling)     - forecast(rolling)    -> cost of forecast error
    Compare on revenue net of fees, before degradation value, so that the split
    is about the market side only.
    """

    def gross(r):
        return r.daily["revenue_energy_eur"].sum() - r.daily["fees_eur"].sum()

    a, b, c = gross(full_pf), gross(rolling_oracle), gross(rolling_forecast)
    return pd.Series(
        {
            "bound_eur": a,
            "horizon_loss_eur": a - b,
            "forecast_loss_eur": b - c,
            "realized_eur": c,
            "capture_%": 100 * c / a if a else float("nan"),
        }
    )
