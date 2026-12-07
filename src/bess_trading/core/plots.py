"""Diagnostic plots (matplotlib, static PNG)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .backtest import BacktestResult
from .timeutils import MARKET_TZ

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update(
    {
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.titlecolor": INK,
        "legend.frameon": False,
        "legend.labelcolor": INK2,
        "lines.linewidth": 2,
    }
)


def cumulative_net(results: list[BacktestResult], path: Path, title: str = "Cumulative net revenue"):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, r in enumerate(results[:8]):
        y = r.daily["net_eur"].cumsum() / 1000
        x = pd.to_datetime(y.index)
        ax.plot(x, y, color=SERIES[i], label=r.name)
        if len(results) <= 4:
            ax.annotate(
                f"{y.iloc[-1]:,.1f}k",
                (x[-1], y.iloc[-1]),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                color=INK,
                fontsize=8,
            )
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_ylabel("kEUR (net of fees and ageing beyond idle)")
    ax.set_title(title, loc="left")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def dispatch_week(res: BacktestResult, path: Path, start: str | None = None, days: int = 7):
    d = res.dispatch
    loc = d.index.tz_convert(MARKET_TZ)
    t0 = pd.Timestamp(start, tz=MARKET_TZ) if start else loc[0].normalize()
    m = (loc >= t0) & (loc < t0 + pd.Timedelta(days=days))
    w, x = d.loc[m], loc[m]
    fig, (a1, a2, a3) = plt.subplots(
        3, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1.3, 1.3]}
    )
    a1.step(x, w["price_eur_mwh"], where="post", color=SERIES[0], label="realized DA price")
    if (w["forecast_eur_mwh"] != w["price_eur_mwh"]).any():
        a1.step(
            x, w["forecast_eur_mwh"], where="post", color=SERIES[1], lw=1.4, label="forecast used to plan"
        )
    a1.set_ylabel("EUR/MWh")
    a1.legend(loc="lower right", bbox_to_anchor=(1, 1.0), fontsize=8, ncol=2)
    a1.set_title(f"Dispatch: {res.name}", loc="left")
    a2.fill_between(x, w["net_mw"], step="post", color=SERIES[2], lw=0)
    a2.axhline(0, color=AXIS, lw=1)
    a2.set_ylabel("MW (+ discharge)")
    a3.plot(x, w["soc_frac"] * 100, color=SERIES[6])
    a3.set_ylabel("SOC (% usable)")
    a3.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def soh_paths(results: list[BacktestResult], path: Path):
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, r in enumerate(results[:8]):
        y = r.daily["soh_end"] * 100
        ax.plot(pd.to_datetime(y.index), y, color=SERIES[i], label=r.name)
    ax.set_ylabel("SOH (%)")
    ax.set_title("State of health under each strategy (evaluator model)", loc="left")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
