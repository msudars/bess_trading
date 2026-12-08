"""Compare Runs: summary table, cumulative net, regret waterfall, cycling vs value captured."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bess_trading.ui.components import (
    empty_state,
    end_labels,
    mode,
    page_header,
    run_daily,
    run_picker,
    run_regret,
    run_summary,
    runs_table,
    strategy_colors,
    style,
)  # fmt: skip
from bess_trading.ui.theme import CATEGORICAL, INK_2

page_header("Compare Runs", "Strategies across runs, scored by the same evaluator within each run.")
runs = run_picker()
if runs.empty:
    empty_state("No runs selected. Launch one on **Run Experiment**, or run `make demo`.")
    st.stop()
colors = strategy_colors(runs_table())
multi = len(runs) > 1
DASHES, SYMBOLS = ["solid", "dash", "dot", "dashdot"], ["circle", "square", "diamond", "triangle-up"]
run_style = {rid: i % 4 for i, rid in enumerate(runs["run_id"])}


def label(run_id: str, strategy: str) -> str:
    return f"{strategy} [{run_id[-8:]}]" if multi else strategy


pairs = [(r.run_id, r.path, s.strip()) for r in runs.itertuples() for s in r.strategies.split(",")]
options = [label(rid, s) for rid, _, s in pairs]
chosen = set(st.sidebar.multiselect("Strategies", options, default=options))
pairs = [p for p in pairs if label(p[0], p[2]) in chosen]
if not pairs:
    empty_state("Pick at least one strategy.")
    st.stop()
if multi:
    st.caption("Color = strategy, line dash / marker = run (run hash in brackets).")

# ------------------------------------------------------------------- summary
COLS = {
    "net_eur": "Net (EUR)",
    "net_eur_per_mw_year": "Net (EUR/MW/yr)",
    "efc_per_day": "EFC/day",
    "revenue_per_mwh_discharged": "Revenue/MWh discharged (EUR/MWh)",
    "soh_end": "SOH end (%)",
    "capture_%": "Capture vs benchmark (%)",
}
rows = []
for rid, path, s in pairs:
    row = run_summary(path).loc[s, list(COLS)].rename(COLS)
    row["SOH end (%)"] *= 100
    rows.append({"Run": rid[-8:], "Strategy": s, **row.to_dict()})
summary = pd.DataFrame(rows)
if not multi:
    summary = summary.drop(columns="Run")
st.subheader("Summary")
st.dataframe(summary.round(2), hide_index=True, width="stretch")
st.download_button("Download CSV", summary.to_csv(index=False), "summary.csv", "text/csv")

# ------------------------------------------------------------ cumulative net
fig = go.Figure()
series = {}
for rid, path, s in pairs:
    cum = run_daily(path, s)["net_eur"].cumsum() / 1000
    cum.index = pd.to_datetime(cum.index)
    name = label(rid, s)
    series[name] = cum
    fig.add_scatter(x=cum.index, y=cum, name=name, line=dict(color=colors[s], dash=DASHES[run_style[rid]]),
                    hovertemplate="%{x|%d %b %Y}<br>%{y:.2f} kEUR<extra>" + name + "</extra>")  # fmt: skip
end_labels(fig, series, {label(rid, s): colors[s] for rid, _, s in pairs})
fig.update_layout(showlegend=len(series) > 1, hovermode="x unified")
fig.update_yaxes(title_text="Cumulative net revenue (kEUR)")
fig.update_xaxes(title_text="Delivery date")
st.plotly_chart(style(fig, "Cumulative net revenue after ageing cost"), width="stretch")

left, right = st.columns(2)
# ----------------------------------------------------------- regret waterfall
with left:
    reg_opts = {}
    for rid, path, s in pairs:
        reg = run_regret(path)
        if reg is not None and s in reg.index:
            reg_opts[label(rid, s)] = reg.loc[s]
    if not reg_opts:
        empty_state("Regret needs a run with a full perfect-foresight strategy and a rolling oracle.")
    else:
        pick = st.selectbox("Regret for", list(reg_opts))
        r = reg_opts[pick]
        wf = go.Figure(
            go.Waterfall(
                x=["Bound (full PF)", "− Horizon loss", "− Forecast loss", "Realized"],
                y=[r.bound_eur / 1000, -r.horizon_loss_eur / 1000, -r.forecast_loss_eur / 1000, r.realized_eur / 1000],
                measure=["absolute", "relative", "relative", "total"],
                totals=dict(marker_color=CATEGORICAL[mode()][0]),
                decreasing=dict(marker_color=INK_2[mode()]),
                increasing=dict(marker_color=INK_2[mode()]),
                connector=dict(line=dict(color=INK_2[mode()], width=1)),
                hovertemplate="%{x}: %{y:.2f} kEUR<extra></extra>",
                textposition="outside", texttemplate="%{y:.1f}",
            )
        )  # fmt: skip
        wf.update_yaxes(title_text="Revenue net of fees (kEUR)")
        st.plotly_chart(style(wf, f"Regret decomposition: {pick}"), width="stretch")
        st.caption(
            f"Market side, before ageing. Bound = `{r.bound_strategy}`, oracle = `{r.oracle_strategy}`. "
            f"Capture {r['capture_%']:.1f} %."
        )

# -------------------------------------------------------------------- scatter
with right:
    sc = go.Figure()
    for rid, path, s in pairs:
        row = run_summary(path).loc[s]
        name = label(rid, s)
        sc.add_scatter(
            x=[row.efc_per_day], y=[row.revenue_per_mwh_discharged], name=name, mode="markers+text",
            text=[name] if len(pairs) <= 4 else None, textposition="top center",
            textfont=dict(color=INK_2[mode()], size=11),
            marker=dict(color=colors[s], size=12, symbol=SYMBOLS[run_style[rid]]),
            hovertemplate=f"{name}<br>%{{x:.2f}} EFC/day<br>%{{y:.1f}} EUR/MWh<extra></extra>",
        )  # fmt: skip
    sc.update_layout(showlegend=len(pairs) > 1)
    sc.update_xaxes(title_text="Cycling (EFC/day)")
    sc.update_yaxes(title_text="Revenue per MWh discharged (EUR/MWh)")
    st.plotly_chart(style(sc, "Cycling vs value per MWh"), width="stretch")
