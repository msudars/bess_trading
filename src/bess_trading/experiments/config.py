"""Experiment config (pydantic v2), loaded from YAML."""

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelSpec(BaseModel):
    """`{type: name, params: {...}}`; extra keys are merged into params (`{type: lag_blend, lags: ...}`)."""

    model_config = ConfigDict(extra="allow")
    type: str
    params: dict[str, Any] = Field(default_factory=dict)

    def kwargs(self) -> dict[str, Any]:
        return {**self.params, **(self.model_extra or {})}


class MarketConfig(_Strict):
    source: Literal["entsoe", "synthetic", "csv"]
    zone: str = "DK_1"
    synthetic_style: Literal["DK1", "NO1"] = "DK1"
    synthetic_seed: int = 0
    csv_path: str | None = None
    vintage: str | None = None  # entsoe only; None = latest vintage covering the window
    start: date
    end: date
    warmup_days: int = Field(8, ge=7)  # loaded before `start`; the backtester needs 7

    @model_validator(mode="after")
    def _check(self):
        if self.end < self.start:
            raise ValueError("market.end is before market.start")
        if self.source == "csv" and not self.csv_path:
            raise ValueError("market.csv_path is required for source: csv")
        return self


class BatteryConfig(_Strict):
    power_mw: float = Field(1.0, gt=0)
    energy_mwh: float = Field(2.0, gt=0)
    rte: float = Field(0.90, gt=0, le=1)  # split evenly: eta_charge = eta_discharge = sqrt(rte)
    soc_min: float = 0.05
    soc_max: float = 0.95
    soc_initial: float = 0.50
    grid_fee_charge_eur_mwh: float = 0.0
    grid_fee_discharge_eur_mwh: float = 0.0
    replacement_cost_eur_per_mwh: float = 250_000.0
    eol_soh: float = 0.80


class BacktestSettings(_Strict):
    horizon_days: int = Field(2, ge=1)
    prevent_simultaneous: bool = False
    enforce_hourly_blocks: bool = True
    terminal_soc_frac: float | None = None


class StrategyConfig(_Strict):
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")  # also a file name
    kind: Literal["perfect_foresight", "rolling"]
    forecaster: ModelSpec | None = None
    planner: ModelSpec = ModelSpec(type="none")

    @model_validator(mode="after")
    def _check(self):
        if self.kind == "rolling" and self.forecaster is None:
            raise ValueError(f"strategy {self.name!r}: rolling needs a forecaster")
        if self.kind == "perfect_foresight" and self.forecaster is not None:
            raise ValueError(f"strategy {self.name!r}: perfect_foresight takes no forecaster")
        return self


class ExperimentConfig(_Strict):
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    market: MarketConfig
    battery: BatteryConfig = BatteryConfig()
    backtest: BacktestSettings = BacktestSettings()
    evaluator: ModelSpec
    strategies: list[StrategyConfig] = Field(min_length=1)
    benchmark: str

    @field_validator("strategies")
    @classmethod
    def _unique(cls, v):
        names = [s.name for s in v]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate strategy names: {names}")
        return v

    @model_validator(mode="after")
    def _benchmark_exists(self):
        if self.benchmark not in {s.name for s in self.strategies}:
            raise ValueError(f"benchmark {self.benchmark!r} is not a strategy")
        return self

    def resolved(self) -> dict:
        """Fully resolved config (defaults filled), JSON-safe."""
        return self.model_dump(mode="json")

    def hash8(self) -> str:
        blob = json.dumps(self.resolved(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:8]


def load_config(path: str | Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(yaml.safe_load(Path(path).read_text()))
