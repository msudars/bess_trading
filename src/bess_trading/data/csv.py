"""Load your own price file onto the 15-min UTC grid."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .entsoe import to_quarter_hour_grid


def load_prices_csv(
    path: str | Path, time_col: str = "time", price_col: str = "price", tz: str = "UTC"
) -> pd.DataFrame:
    """Load your own price file (e.g. Nord Pool export). Timestamps = start of period."""
    raw = pd.read_csv(path)
    idx = pd.to_datetime(raw[time_col])
    idx = idx.dt.tz_localize(tz) if idx.dt.tz is None else idx
    ser = pd.Series(raw[price_col].to_numpy(dtype=float), index=pd.DatetimeIndex(idx))
    return to_quarter_hour_grid(ser)
