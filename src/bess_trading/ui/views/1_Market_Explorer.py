"""Market Explorer: prices, intraday shape and daily arbitrage spread by zone."""

import zlib
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bess_trading.core.timeutils import MARKET_TZ, market_dates
from bess_trading.data import ZONES, synthetic_day_ahead_prices
from bess_trading.data.vintage import load_vintage_prices
from bess_trading.ui.components import data_dir, demo_mode, empty_state, mode, page_header, style
from bess_trading.ui.theme import SEQUENTIAL, color_map

page_header("Market Explorer", "Day-ahead prices by zone. Times shown in CET/CEST (delivery days).")

SOURCES = ["Synthetic", "ENTSO-E (local vintages)"]
source = st.sidebar.radio("Data", SOURCES, index=0 if demo_mode() else 1)
zones = st.sidebar.multiselect("Zone (up to 4)", ZONES, default=["DK_1", "NO_1"], max_selections=4)
rng = st.sidebar.date_input(
    "Delivery dates",
    (date(2025, 9, 1), date(2025, 10, 31)),
    min_value=date(2015, 1, 1),
    max_value=date.today(),
)
duration_h = st.sidebar.select_slider("Battery duration for spread (h)", [1, 2, 4], value=2)


@st.cache_data
def zone_prices(zone: str, start: date, end: date, source: str) -> pd.DataFrame | None:
    if source == "Synthetic":  # NOT market data: pipeline exploration only
        hydro = zone.startswith(("NO", "SE_1", "SE_2", "FI"))
        seed = zlib.crc32(zone.encode()) % 1000
        return synthetic_day_ahead_prices(str(start), str(end), seed=seed, style="NO1" if hydro else "DK1")
    try:
        return load_vintage_prices(zone, start, end, None, data_dir())[0]
    except (FileNotFoundError, ValueError):
        return None


def daily_spread(p: pd.Series, k: int) -> pd.Series:
    """Mean of the top-k minus the bottom-k quarter-hour prices of each delivery day."""

    def one(x):
        v = np.sort(x.to_numpy())
        return v[-k:].mean() - v[:k].mean()

    return p.groupby(market_dates(p.index)).apply(one)


if len(rng) != 2 or not zones:
    empty_state("Pick at least one zone and a start and end date.")
    st.stop()
start, end = rng
frames = {z: zone_prices(z, start, end, source) for z in zones}
missing = [z for z, f in frames.items() if f is None]
if missing:
    st.warning(
        f"No local vintage covers {start}..{end} for {', '.join(missing)}. "
        f"Fetch with `bess fetch --zone {missing[0]} --start {start} --end {end}` (needs ENTSOE_API_KEY)."
    )
frames = {z: f for z, f in frames.items() if f is not None}
if not frames:
    st.stop()
if source == "Synthetic":
    st.caption("Synthetic prices: shaped like DK1 (wind/solar) or NO1 (hydro). Not for conclusions.")
colors = color_map(frames, mode())
k = duration_h * 4

# ---------------------------------------------------------------- price series
fig = go.Figure()
for z, f in frames.items():
    s = f["price_eur_mwh"].tz_convert(MARKET_TZ)
    fig.add_scatter(x=s.index, y=s, name=z, line=dict(color=colors[z], shape="hv"),
                    hovertemplate="%{x|%a %d %b %H:%M}<br>%{y:.2f} EUR/MWh<extra>" + z + "</extra>")  # fmt: skip
fig.update_layout(showlegend=len(frames) > 1, hovermode="x unified")
fig.update_yaxes(title_text="Price (EUR/MWh)")
fig.update_xaxes(title_text="Delivery time (CET/CEST)")
title = "Day-ahead price" + ("" if len(frames) > 1 else f": {next(iter(frames))}")
st.plotly_chart(style(fig, title), width="stretch")

# --------------------------------------------------------------------- heatmap
hz = st.selectbox("Heatmap zone", list(frames), key="heat_zone") if len(frames) > 1 else next(iter(frames))
s = frames[hz]["price_eur_mwh"].tz_convert(MARKET_TZ)
grid = s.groupby([s.index.strftime("%H:%M"), market_dates(s.index)]).mean().unstack()  # DST fall-back -> mean
heat = go.Figure(
    go.Heatmap(
        z=grid.to_numpy(), x=grid.columns, y=grid.index, colorscale=SEQUENTIAL[mode()],
        zmin=np.nanpercentile(grid, 2), zmax=np.nanpercentile(grid, 98),
        colorbar=dict(title=dict(text="EUR/MWh", side="right")),
        hovertemplate="%{x}<br>%{y}<br>%{z:.2f} EUR/MWh<extra></extra>",
    )
)  # fmt: skip
heat.update_yaxes(title_text="Time of day (CET/CEST)", autorange="reversed", nticks=13)
heat.update_xaxes(title_text="Delivery date", showgrid=False)
st.plotly_chart(style(heat, f"Price by time of day: {hz}", height=460), width="stretch")
st.caption(
    "Color scale clipped to the 2nd–98th percentile so spikes do not wash out the daily shape; hover shows exact prices."
)

# -------------------------------------------------------------- spread + table
spreads = {z: daily_spread(f["price_eur_mwh"], k) for z, f in frames.items()}
box = go.Figure()
for z, sp in spreads.items():
    box.add_box(y=sp, name=z, marker_color=colors[z], line_width=2, boxpoints="outliers",
                hovertemplate="%{y:.1f} EUR/MWh<extra>" + z + "</extra>")  # fmt: skip
box.update_layout(showlegend=False)
box.update_yaxes(title_text="Daily spread (EUR/MWh)", rangemode="tozero")
st.plotly_chart(
    style(box, f"Daily top-{k} minus bottom-{k} quarter-hours ({duration_h} h battery)"), width="stretch"
)
st.caption(
    f"For each delivery day: mean of the {k} highest minus the {k} lowest quarter-hour prices. "
    f"Roughly what a {duration_h} h battery could capture per MWh, before losses and ageing."
)
tab = pd.DataFrame(
    {
        z: {
            "Mean (EUR/MWh)": f["price_eur_mwh"].mean(),
            "Std (EUR/MWh)": f["price_eur_mwh"].std(),
            "Negative quarter-hours (%)": 100 * (f["price_eur_mwh"] < 0).mean(),
            f"Median daily spread, {duration_h} h (EUR/MWh)": spreads[z].median(),
        }
        for z, f in frames.items()
    }
).T
st.subheader("Summary by zone")
st.dataframe(tab.round(1), width="stretch")
