"""Synthetic day-ahead prices for pipeline testing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.timeutils import MARKET_TZ, MTU, SDAC_15MIN_START


def synthetic_day_ahead_prices(
    start: str = "2024-01-01", end: str = "2025-12-31", seed: int = 0, style: str = "DK1"
) -> pd.DataFrame:
    """Synthetic DA prices for testing the pipeline. NOT for drawing conclusions.

    style="DK1": wind/solar-like (midday solar dip, evening peak, occasional
                 negative prices, spikes)
    style="NO1": hydro-flattened (small intraday spread, slow level drift)
    Before 2025-10-01 the price is averaged per hour, mimicking the hourly product.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range(
        pd.Timestamp(start, tz=MARKET_TZ),
        pd.Timestamp(end, tz=MARKET_TZ) + pd.Timedelta(days=1),
        freq=MTU,
        inclusive="left",
    ).tz_convert("UTC")
    loc = idx.tz_convert(MARKET_TZ)
    h = loc.hour + loc.minute / 60.0
    doy = loc.day_of_year.to_numpy()
    dow = loc.day_of_week.to_numpy()
    days = (loc.normalize() - loc.normalize()[0]).days.to_numpy()
    nd = days.max() + 1

    # slow daily level: AR(1) + seasonality (higher in winter)
    lvl = np.zeros(nd)
    for t in range(1, nd):
        lvl[t] = 0.9 * lvl[t - 1] + rng.normal(0, 8 if style == "DK1" else 3)
    season = 15 * np.cos(2 * np.pi * (np.arange(nd) - 15) / 365.25)
    base = (70 if style == "DK1" else 45) + season + lvl
    base_q = base[days]

    if style == "DK1":
        solar_amp = 25 + 20 * np.sin(2 * np.pi * (doy - 80) / 365.25)  # stronger in summer
        shape = (
            18 * np.exp(-((h - 8) ** 2) / 3)
            + 35 * np.exp(-((h - 18.5) ** 2) / 4)
            - solar_amp * np.exp(-((h - 13) ** 2) / 6)
            - 12 * np.exp(-((h - 3) ** 2) / 4)
        )
        wind = np.repeat(rng.normal(0, 18, nd), 1)[days]
        price = base_q + shape - np.maximum(wind, 0) * 0.8 + rng.normal(0, 6, len(idx))
        neg = (rng.random(nd) < 0.04)[days] & (h > 10) & (h < 16)
        price = np.where(neg, -np.abs(rng.normal(15, 10, len(idx))), price)
        spikes = rng.random(len(idx)) < 0.002
        price = price + spikes * rng.exponential(150, len(idx))
    else:
        shape = (
            6 * np.exp(-((h - 8.5) ** 2) / 4)
            + 8 * np.exp(-((h - 18) ** 2) / 5)
            - 4 * np.exp(-((h - 3) ** 2) / 5)
        )
        price = base_q + shape + rng.normal(0, 2, len(idx))
    price = price - (dow >= 5) * (8 if style == "DK1" else 3)

    df = pd.DataFrame({"price_eur_mwh": price}, index=idx)
    hourly = df.index < SDAC_15MIN_START
    df.loc[hourly, "price_eur_mwh"] = (
        df.loc[hourly, "price_eur_mwh"].groupby(df.index[hourly].floor("h")).transform("mean")
    )
    df["native_res_min"] = np.where(hourly, 60, 15)
    return df.round({"price_eur_mwh": 2})
