"""Shared UI helpers: paths, demo mode, cached result loading (via experiments.store only), chart styling."""

import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..experiments import store
from . import theme  # noqa: F401  (registers the plotly templates)
from .theme import INK_2, color_map


def runs_dir() -> Path:
    return Path(os.environ.get("BESS_RUNS_DIR", "runs"))


def configs_dir() -> Path:
    return Path(os.environ.get("BESS_CONFIGS_DIR", "configs"))


def data_dir() -> Path:
    return Path(os.environ.get("BESS_DATA_DIR", "data"))


def mode() -> str:
    # ponytail: st.context.theme can be stale on a session's first load (streamlit#11920), so the
    # first view may use the light template on a dark page until the next rerun; fix upstream.
    return "dark" if st.context.theme.type == "dark" else "light"


def demo_mode() -> bool:
    return not os.environ.get("ENTSOE_API_KEY")


def page_header(title: str, caption: str | None = None):
    st.set_page_config(page_title=f"{title} · bess-trading", layout="wide")
    st.title(title)
    if caption:
        st.caption(caption)
    if demo_mode():
        st.info(
            "Demo mode: no ENTSOE_API_KEY set. Market data defaults to synthetic prices.",
            icon=":material/info:",
        )


def style(fig: go.Figure, title: str | None = None, height: int = 420) -> go.Figure:
    fig.update_layout(template=f"bess_{mode()}", title_text=title, height=height)
    if sum(t.showlegend is not False for t in fig.data) > 6:  # long legends go right, not over the title
        fig.update_layout(legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02))
    return fig


def end_labels(fig: go.Figure, series: dict[str, pd.Series], colors: dict[str, str]):
    """Direct labels at the last point for <= 4 series (the legend stays): colored key, ink text."""
    if len(series) > 4:
        return
    for name, s in series.items():
        if len(s):
            fig.add_annotation(
                x=s.index[-1], y=s.iloc[-1], showarrow=False, xanchor="left", xshift=6,
                text=f"<span style='color:{colors[name]}'>■</span> {name}",
                font=dict(color=INK_2[mode()], size=12),
            )  # fmt: skip
    fig.update_layout(margin_r=160)


def empty_state(msg: str):
    st.info(msg, icon=":material/folder_open:")


# ---------------------------------------------------------------- cached loads
@st.cache_data(ttl=10)
def _runs_table(path: str) -> pd.DataFrame:
    return store.list_runs(path)


def runs_table() -> pd.DataFrame:
    return _runs_table(str(runs_dir()))


@st.cache_data
def run_summary(path: str) -> pd.DataFrame:
    return store.load_run(path).summary


@st.cache_data
def run_config(path: str) -> dict:
    return store.load_run(path).config


@st.cache_data
def run_daily(path: str, strategy: str) -> pd.DataFrame:
    return store.load_run(path).daily(strategy)


@st.cache_data
def run_dispatch(path: str, strategy: str) -> pd.DataFrame:
    return store.load_run(path).dispatch(strategy)


@st.cache_data
def run_regret(path: str) -> pd.DataFrame | None:
    return store.load_run(path).regret()


def strategy_colors(runs: pd.DataFrame) -> dict[str, str]:
    """Colors keyed by strategy name over every strategy in `runs` (filter-stable)."""
    names = {s.strip() for row in runs["strategies"] for s in row.split(",")}
    return color_map(names, mode())


def run_picker(label: str = "Runs", multi: bool = True, key: str = "runs") -> pd.DataFrame:
    """Sidebar filters in the standard order: zone -> runs. Returns the selected rows of runs_table()."""
    runs = runs_table()
    if runs.empty:
        return runs
    zones = sorted(runs["zone"].unique())
    pick_z = st.sidebar.multiselect("Zone", zones, default=zones, key=f"{key}_zone")
    runs = runs[runs["zone"].isin(pick_z)]
    labels = dict(zip(runs["run_id"], runs["path"], strict=True))
    preselect = st.session_state.get("last_run_id")
    if multi:
        default = [preselect] if preselect in labels else list(labels)[:1]
        ids = st.sidebar.multiselect(
            label,
            list(labels),
            default=default,
            key=key,
            max_selections=4,
            help="Up to 4 runs (one line dash / marker shape each)",
        )
    else:
        opts = list(labels)
        ids = [
            st.sidebar.selectbox(
                label, opts, index=opts.index(preselect) if preselect in opts else 0, key=key
            )
        ]
    return runs[runs["run_id"].isin([i for i in ids if i])]
