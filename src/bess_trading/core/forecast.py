"""Price forecasters with an explicit information set.

The backtester calls `predict(history, target_index)` where `history` has
ALREADY been truncated to what was known at day-ahead gate closure (12:00 CET on
D-1), i.e. all prices with delivery date <= D-1. A forecaster never receives
the full series, so lookahead can't happen by accident.

`PerfectForesight` is the one exception: it's flagged `uses_future = True`, and
the backtester hands it the realized prices explicitly. It exists as a benchmark.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import timedelta

import numpy as np
import pandas as pd

from .timeutils import market_dates, slot_labels


class PriceForecaster(ABC):
    name: str = "base"
    uses_future: bool = False

    @abstractmethod
    def predict(self, history: pd.Series, target_index: pd.DatetimeIndex) -> pd.Series:
        """Forecast EUR/MWh on `target_index` (UTC) from `history` (UTC, truncated)."""


class PerfectForesight(PriceForecaster):
    name = "oracle"
    uses_future = True

    def predict(self, history, target_index):  # pragma: no cover - backtester bypasses this
        raise RuntimeError("PerfectForesight is fed realized prices by the backtester.")


class LagBlendForecaster(PriceForecaster):
    """Weighted blend of same-wall-clock-slot prices from earlier days.

    LagBlendForecaster({1: 1.0})          -> persistence ("tomorrow looks like today")
    LagBlendForecaster({1: 0.5, 7: 0.5})  -> yesterday / same weekday last week blend
    LagBlendForecaster({d: 1/7 for d in range(1, 8)}) -> 7-day slot mean

    Days are aligned by local wall-clock time, so DST days work (missing slots
    are filled from neighbours). If a lag points to a day that's not yet known
    (e.g. lag 1 for D+1 when planning a 48 h horizon), the most recent known
    day is used instead.
    """

    def __init__(self, lag_weights: dict[int, float], name: str | None = None):
        w = {int(k): float(v) for k, v in lag_weights.items() if v != 0}
        s = sum(w.values())
        self.lag_weights = {k: v / s for k, v in w.items()}
        self.name = name or "lag" + "+".join(f"{k}" for k in sorted(self.lag_weights))

    def predict(self, history, target_index):
        h = history.dropna()
        if h.empty:
            raise ValueError("empty history")
        # only the last max(lag)+1 days can matter: trim for speed
        h = h[h.index >= h.index[-1] - pd.Timedelta(days=max(self.lag_weights) + 2)]
        hdates = market_dates(h.index)
        by_day = {d: pd.Series(g.to_numpy(), index=slot_labels(g.index)) for d, g in h.groupby(hdates)}
        by_day = {d: s[~s.index.duplicated()] for d, s in by_day.items()}
        known = sorted(by_day)
        last_known = known[-1]

        tdates = market_dates(target_index)
        tslots = slot_labels(target_index)
        out = np.zeros(len(target_index))
        for lag, w in self.lag_weights.items():
            vals = np.empty(len(target_index))
            for d in np.unique(tdates):
                src = d - timedelta(days=lag)
                if src not in by_day:
                    src = last_known if src > last_known else _nearest_before(known, src)
                day = by_day[src]
                m = tdates == d
                vals[m] = day.reindex(tslots[m]).ffill().bfill().to_numpy()
            out += w * vals
        return pd.Series(out, index=target_index, name="forecast_eur_mwh")


def _nearest_before(known: list, d):
    cands = [k for k in known if k <= d]
    return cands[-1] if cands else known[0]
