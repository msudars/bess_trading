"""ENTSO-E Transparency Platform loader and mixed-resolution -> 15-min grid expansion."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.timeutils import MARKET_TZ, MTU, SDAC_15MIN_START

ZONES = [
    "NO_1",
    "NO_2",
    "NO_3",
    "NO_4",
    "NO_5",
    "SE_1",
    "SE_2",
    "SE_3",
    "SE_4",
    "DK_1",
    "DK_2",
    "FI",
    "DE_LU",
]


def fetch_day_ahead_prices(
    zone: str,
    start: str,
    end: str,
    api_key: str | None = None,
    cache_dir: str | Path = "data/raw",
) -> pd.DataFrame:
    """Download SDAC day-ahead prices for `zone` between delivery dates [start, end].

    * Needs an ENTSO-E Transparency Platform API token (env var ENTSOE_API_KEY,
      or the `api_key` argument).
    * Fetches month by month and caches each month as parquet under cache_dir/zone/,
      so reruns are offline and you can keep fixed data vintages.
    """
    from entsoe import EntsoePandasClient  # lazy import

    api_key = api_key or os.environ.get("ENTSOE_API_KEY")
    if not api_key:
        raise RuntimeError("Set ENTSOE_API_KEY or pass api_key=...")
    client = EntsoePandasClient(api_key=api_key)
    cache = Path(cache_dir) / zone
    cache.mkdir(parents=True, exist_ok=True)

    s = pd.Timestamp(start, tz=MARKET_TZ)
    e = pd.Timestamp(end, tz=MARKET_TZ) + pd.Timedelta(days=1)
    parts = []
    for m0 in pd.date_range(s.normalize().replace(day=1), e, freq="MS", tz=MARKET_TZ):
        m1 = m0 + pd.offsets.MonthBegin(1)
        f = cache / f"{m0:%Y-%m}.parquet"
        is_complete_month = m1 <= pd.Timestamp.now(tz=MARKET_TZ).normalize()
        if f.exists():
            ser = pd.read_parquet(f)["price"]
        else:
            ser = client.query_day_ahead_prices(zone, start=m0, end=m1)
            if isinstance(ser, pd.DataFrame):
                ser = ser.iloc[:, 0]
            ser = ser.tz_convert("UTC")
            ser = ser[(ser.index >= m0.tz_convert("UTC")) & (ser.index < m1.tz_convert("UTC"))]
            if is_complete_month:
                ser.to_frame("price").to_parquet(f)
        parts.append(ser)
    raw = pd.concat(parts).sort_index()
    raw = raw[~raw.index.duplicated(keep="last")]
    df = to_quarter_hour_grid(raw)
    return df.loc[(df.index >= s.tz_convert("UTC")) & (df.index < e.tz_convert("UTC"))]


def to_quarter_hour_grid(raw: pd.Series, max_gap: pd.Timedelta = pd.Timedelta(hours=1)) -> pd.DataFrame:
    """Expand a mixed-resolution price series onto a regular 15-min UTC grid.

    Each value holds until the next timestamp, up to `max_gap`. Longer gaps stay NaN
    (real missing data) and are reported, not silently filled.
    """
    raw = raw.dropna().sort_index()
    raw.index = raw.index.tz_convert("UTC")
    end = raw.index[-1] + (max_gap if raw.index[-1] < SDAC_15MIN_START else MTU)
    grid = pd.date_range(raw.index[0], end, freq=MTU, inclusive="left", tz="UTC")
    vals = raw.reindex(grid, method="ffill", tolerance=max_gap - pd.Timedelta(seconds=1))
    df = pd.DataFrame({"price_eur_mwh": vals.astype(float)})
    df["native_res_min"] = np.where(df.index < SDAC_15MIN_START, 60, 15)
    n_missing = int(df["price_eur_mwh"].isna().sum())
    if n_missing:
        print(f"[data] warning: {n_missing} quarter-hours missing after expansion (gaps > {max_gap})")
    return df
