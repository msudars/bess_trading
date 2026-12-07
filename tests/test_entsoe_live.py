"""Live ENTSO-E smoke test across the SDAC 60 -> 15 min switch. Needs ENTSOE_API_KEY."""

import os

import pytest
from dotenv import load_dotenv

from bess_trading.core.timeutils import SDAC_15MIN_START, market_dates
from bess_trading.data import fetch_day_ahead_prices

load_dotenv()
pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("ENTSOE_API_KEY"), reason="ENTSOE_API_KEY not set"),
]


def test_no1_across_15min_switch(tmp_path):
    df = fetch_day_ahead_prices("NO_1", "2025-09-24", "2025-10-07", cache_dir=tmp_path)
    assert not df["price_eur_mwh"].isna().any()
    per_day = df.groupby(market_dates(df.index)).size()
    assert len(per_day) == 14 and (per_day == 96).all()  # no DST change in this window
    assert (df.loc[df.index < SDAC_15MIN_START, "native_res_min"] == 60).all()
    assert (df.loc[df.index >= SDAC_15MIN_START, "native_res_min"] == 15).all()
    # hourly product before the switch: 4 equal quarters per hour
    pre = df.loc[df.index < SDAC_15MIN_START, "price_eur_mwh"]
    assert (pre.groupby(pre.index.floor("h")).nunique() == 1).all()
    # 15-min product after the switch: prices vary within the hour somewhere
    post = df.loc[df.index >= SDAC_15MIN_START, "price_eur_mwh"]
    assert (post.groupby(post.index.floor("h")).nunique() > 1).any()
