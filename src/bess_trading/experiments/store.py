"""Read run directories. The UI imports results only through this module."""

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml


@dataclass
class Run:
    path: Path
    config: dict
    manifest: dict
    summary: pd.DataFrame

    @property
    def strategies(self) -> list[str]:
        return [s["name"] for s in self.config["strategies"]]

    def prices(self) -> pd.DataFrame:
        return pd.read_parquet(self.path / "prices.parquet")

    def regret(self) -> pd.DataFrame | None:
        f = self.path / "regret.parquet"
        return pd.read_parquet(f) if f.exists() else None

    def daily(self, strategy: str) -> pd.DataFrame:
        return pd.read_parquet(self.path / "daily" / f"{strategy}.parquet")

    def dispatch(self, strategy: str) -> pd.DataFrame:
        return pd.read_parquet(self.path / "dispatch" / f"{strategy}.parquet")


def load_run(path: str | Path) -> Run:
    path = Path(path)
    return Run(
        path=path,
        config=yaml.safe_load((path / "config.yaml").read_text()),
        manifest=json.loads((path / "manifest.json").read_text()),
        summary=pd.read_parquet(path / "summary.parquet"),
    )


def list_runs(runs_dir: str | Path = "runs") -> pd.DataFrame:
    """One row per complete run, newest first."""
    rows = []
    for mf in Path(runs_dir).glob("*/manifest.json"):
        r = load_run(mf.parent)
        rows.append(
            {
                "run_id": r.path.name,
                "name": r.manifest["name"],
                "started_utc": r.manifest["started_utc"],
                "source": r.manifest["data_source"],
                "zone": r.config["market"]["zone"],
                "strategies": ", ".join(r.strategies),
                "best_strategy": r.summary["net_eur"].idxmax(),
                "best_net_eur": r.summary["net_eur"].max(),
                "path": str(r.path),
            }
        )
    cols = [
        "run_id",
        "name",
        "started_utc",
        "source",
        "zone",
        "strategies",
        "best_strategy",
        "best_net_eur",
        "path",
    ]
    return pd.DataFrame(rows, columns=cols).sort_values("started_utc", ascending=False, ignore_index=True)
