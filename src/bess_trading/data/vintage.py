"""Immutable ENTSO-E data vintages.

`fetch_vintage` downloads fresh (never from cache), stores each complete month as
`<data_dir>/raw/<zone>/objects/<sha256>.parquet` (content-addressed, never
overwritten) and writes `<data_dir>/vintages/<zone>/<id>.json` mapping month ->
sha256. Revised ENTSO-E data thus becomes a new vintage; old runs stay reproducible.
"""

import hashlib
import json
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from ..core.timeutils import MARKET_TZ
from .entsoe import fetch_day_ahead_prices, to_quarter_hour_grid


def _months(start, end) -> list[str]:
    return [f"{m:%Y-%m}" for m in pd.period_range(pd.Timestamp(start), pd.Timestamp(end), freq="M")]


def fetch_vintage(zone: str, start, end, data_dir: str | Path = "data", api_key: str | None = None) -> str:
    """Download [start, end] for `zone` and record it as a new vintage. Returns the vintage id.

    Only complete months are stored (the loader does not cache the running month).
    """
    data_dir = Path(data_dir)
    objects = data_dir / "raw" / zone / "objects"
    objects.mkdir(parents=True, exist_ok=True)
    vid = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    months = {}
    with tempfile.TemporaryDirectory() as tmp:
        fetch_day_ahead_prices(zone, str(start), str(end), api_key=api_key, cache_dir=tmp)
        for f in sorted((Path(tmp) / zone).glob("*.parquet")):
            sha = hashlib.sha256(f.read_bytes()).hexdigest()
            dest = objects / f"{sha}.parquet"
            if not dest.exists():
                shutil.copyfile(f, dest)
            months[f.stem] = sha
    if not months:
        raise RuntimeError(f"no complete months fetched for {zone} {start}..{end}")
    vdir = data_dir / "vintages" / zone
    vdir.mkdir(parents=True, exist_ok=True)
    meta = {
        "id": vid,
        "zone": zone,
        "fetched_at": vid,
        "start": str(start),
        "end": str(end),
        "months": months,
    }
    (vdir / f"{vid}.json").write_text(json.dumps(meta, indent=2) + "\n")
    return vid


def resolve_vintage(zone: str, start, end, vintage: str | None = None, data_dir: str | Path = "data") -> dict:
    """The pinned vintage, or the latest one covering every month of [start, end]."""
    vdir = Path(data_dir) / "vintages" / zone
    need = set(_months(start, end))
    if vintage:
        f = vdir / f"{vintage}.json"
        if not f.exists():
            raise FileNotFoundError(f"vintage {vintage!r} not found in {vdir}")
        meta = json.loads(f.read_text())
        missing = need - set(meta["months"])
        if missing:
            raise ValueError(f"vintage {vintage} lacks months {sorted(missing)}")
        return meta
    for f in sorted(vdir.glob("*.json"), reverse=True):  # ids sort chronologically
        meta = json.loads(f.read_text())
        if need <= set(meta["months"]):
            return meta
    raise FileNotFoundError(
        f"no vintage for {zone} covers {min(need)}..{max(need)}; run `bess fetch --zone {zone} "
        f"--start {start} --end {end}`"
    )


def load_vintage_prices(
    zone: str, start, end, vintage: str | None = None, data_dir: str | Path = "data"
) -> tuple[pd.DataFrame, str]:
    """15-min price frame for delivery dates [start, end] from a vintage. Returns (frame, vintage id)."""
    meta = resolve_vintage(zone, start, end, vintage, data_dir)
    objects = Path(data_dir) / "raw" / zone / "objects"
    raw = pd.concat(
        pd.read_parquet(objects / f"{meta['months'][m]}.parquet")["price"] for m in _months(start, end)
    ).sort_index()
    df = to_quarter_hour_grid(raw[~raw.index.duplicated(keep="last")])
    s = pd.Timestamp(start, tz=MARKET_TZ).tz_convert("UTC")
    e = (pd.Timestamp(end, tz=MARKET_TZ) + pd.Timedelta(days=1)).tz_convert("UTC")
    return df.loc[(df.index >= s) & (df.index < e)], meta["id"]
