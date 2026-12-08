"""Streamlit entry: `bess ui` (or `streamlit run src/bess_trading/ui/app.py`)."""

import streamlit as st

from bess_trading.ui.components import empty_state, page_header, runs_dir, runs_table


def home():
    page_header("bess-trading", "Degradation-aware battery trading on public day-ahead prices.")

    st.markdown(
        """
    | Page | What it shows |
    |---|---|
    | **Market Explorer** | prices, intraday shape, daily arbitrage spread by zone |
    | **Run Experiment** | edit a config, validate, launch a backtest |
    | **Compare Runs** | summary table, cumulative net, regret, cycling vs value |
    | **Dispatch Inspector** | one week of price, power and SOC for a strategy |
    """
    )
    runs = runs_table()
    st.subheader(f"Runs in `{runs_dir()}`")
    if runs.empty:
        empty_state("No runs yet. Launch one on **Run Experiment**, or run `make demo`.")
    else:
        st.dataframe(runs.drop(columns="path"), hide_index=True, width="stretch")


st.navigation(
    [
        st.Page(home, title="Home", icon=":material/home:", default=True),
        st.Page(
            "views/1_Market_Explorer.py",
            url_path="market",
            title="Market Explorer",
            icon=":material/show_chart:",
        ),
        st.Page(
            "views/2_Run_Experiment.py", url_path="run", title="Run Experiment", icon=":material/play_arrow:"
        ),
        st.Page(
            "views/3_Compare_Runs.py", url_path="compare", title="Compare Runs", icon=":material/leaderboard:"
        ),
        st.Page(
            "views/4_Dispatch_Inspector.py",
            url_path="dispatch",
            title="Dispatch Inspector",
            icon=":material/search:",
        ),
    ]
).run()
