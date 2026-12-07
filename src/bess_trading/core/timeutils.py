"""Time conventions.

* All price/dispatch series are indexed in **UTC** on a regular 15-minute grid.
* Delivery days follow the SDAC convention: a day is a CET/CEST calendar day.
  Europe/Oslo uses the same offsets and DST rules, so we use it as MARKET_TZ.
* Days are NOT assumed to have 96 quarters: DST days have 92 or 100.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MARKET_TZ = "Europe/Oslo"  # same offsets as CET/CEST (SDAC delivery-day convention)
MTU = pd.Timedelta(minutes=15)

# SDAC moved from 60-min to 15-min MTU for delivery day 2025-10-01 (all bidding zones).
SDAC_15MIN_START = pd.Timestamp("2025-10-01 00:00", tz="Europe/Brussels").tz_convert("UTC")


def market_dates(index: pd.DatetimeIndex) -> np.ndarray:
    """Delivery date (CET/CEST calendar day) of each UTC timestamp."""
    return index.tz_convert(MARKET_TZ).date


def slot_labels(index: pd.DatetimeIndex) -> pd.Index:
    """Local wall-clock 'HH:MM' label for each timestamp (used to align days across DST)."""
    return pd.Index(index.tz_convert(MARKET_TZ).strftime("%H:%M"))


def period_hours(index: pd.DatetimeIndex) -> np.ndarray:
    """Duration of each period in hours, from index spacing (last period copies the previous)."""
    if len(index) == 1:
        return np.array([MTU / pd.Timedelta(hours=1)])
    # unit-safe (pandas >= 3 may store datetimes in us or s, so don't use asi8)
    d = np.asarray((index[1:] - index[:-1]) / pd.Timedelta(hours=1), dtype=float)
    return np.append(d, d[-1])
