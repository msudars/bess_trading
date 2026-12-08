"""Dispatch Inspector: one week of price, net power and SOC for one strategy."""

from datetime import timedelta

import numpy as np
import pandas as pd
import streamlit as st
from plotly.subplots import make_subplots

from bess_trading.core.timeutils import MARKET_TZ
from bess_trading.ui.components import (
    empty_state,
    mode,
    page_header,
    run_daily,
    run_dispatch,
    run_picker,
    style,
)
from bess_trading.ui.theme import CATEGORICAL

page_header("Dispatch Inspector", "One week of the committed schedule. Times in CET/CEST.")
runs = run_picker("Run", multi=False, key="dispatch_run")
if runs.empty:
    empty_state("No runs yet. Launch one on **Run Experiment**, or run `make demo`.")
    st.stop()
run = runs.iloc[0]
strategy = st.sidebar.selectbox(
    "Strategy", [s.strip() for s in run.strategies.split(",")], key="dispatch_strategy"
)
daily = run_daily(run.path, strategy)
first, last = daily.index.min(), daily.index.max()

if st.session_state.get("week_for") != (run.run_id, strategy):  # new run/strategy: start at its first day
    st.session_state["week_for"] = (run.run_id, strategy)
    st.session_state["week"] = first


def shift(days: int):
    st.session_state["week"] = min(max(st.session_state["week"] + timedelta(days=days), first), last)


c1, c2, c3 = st.columns([1, 2, 1], vertical_alignment="bottom")
c1.button("← Previous week", on_click=shift, args=(-7,), width="stretch")
c2.date_input("Week starting", min_value=first, max_value=last, key="week")
c3.button("Next week →", on_click=shift, args=(7,), width="stretch")
w0 = st.session_state["week"]
days = [d for d in daily.index if w0 <= d < w0 + timedelta(days=7)]

disp = run_dispatch(run.path, strategy)
loc = disp.index.tz_convert(MARKET_TZ)
lo = pd.Timestamp(w0, tz=MARKET_TZ)
week = disp[(loc >= lo) & (loc < lo + pd.Timedelta(days=7))].copy()
week.index = week.index.tz_convert(MARKET_TZ)
if week.empty:
    empty_state("No dispatch in this week.")
    st.stop()

pal = CATEGORICAL[mode()]
fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.4, 0.3, 0.3])
hov = "%{x|%a %d %b %H:%M}<br>%{y:.2f} "
fig.add_scatter(x=week.index, y=week.price_eur_mwh, name="Realized price", line=dict(color=pal[0], shape="hv"),
                hovertemplate=hov + "EUR/MWh<extra>realized</extra>", row=1, col=1)  # fmt: skip
fc = week.get("forecast_eur_mwh")
if fc is not None and fc.notna().any() and not np.allclose(fc, week.price_eur_mwh, equal_nan=True):
    fig.add_scatter(x=week.index, y=week.forecast_eur_mwh, name="Forecast used", line=dict(color=pal[1], shape="hv"),
                    hovertemplate=hov + "EUR/MWh<extra>forecast</extra>", row=1, col=1)  # fmt: skip
fig.add_scatter(x=week.index, y=week.net_mw, name="Net power", showlegend=False, line=dict(color=pal[0], shape="hv"),
                hovertemplate=hov + "MW<extra>net (+ = discharge)</extra>", row=2, col=1)  # fmt: skip
fig.add_scatter(x=week.index, y=100 * week.soc_frac, name="SOC", showlegend=False, line=dict(color=pal[0]),
                hovertemplate=hov + "%<extra>SOC (usable)</extra>", row=3, col=1)  # fmt: skip
fig.update_yaxes(title_text="Price (EUR/MWh)", row=1, col=1)
fig.update_yaxes(title_text="Net power (MW)", row=2, col=1)
fig.update_yaxes(title_text="SOC (% usable)", range=[0, 100], row=3, col=1)
fig.update_xaxes(title_text="Delivery time (CET/CEST)", row=3, col=1)
fig.update_layout(hovermode="x unified")
st.plotly_chart(style(fig, f"{strategy}: week of {w0:%d %b %Y}", height=720), width="stretch")
st.caption(
    "Net power: + = discharging (selling), − = charging. SOC relative to current usable energy (nameplate × SOH)."
)

COLS = {
    "revenue_energy_eur": "Revenue (EUR)",
    "planned_revenue_eur": "Planned revenue (EUR)",
    "efc": "EFC",
    "planning_cost_eur_mwh": "Planning cost (EUR/MWh)",
    "mae_forecast": "Forecast MAE (EUR/MWh)",
}
tab = daily.loc[days, list(COLS)].rename(columns=COLS)
tab.insert(2, "Realized − planned (EUR)", tab["Revenue (EUR)"] - tab["Planned revenue (EUR)"])
st.subheader("Days")
st.dataframe(tab.round(2), width="stretch")
