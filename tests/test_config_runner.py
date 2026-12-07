import json
from pathlib import Path

import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from bess_trading import BacktestConfig, LagBlendForecaster, run_rolling_backtest
from bess_trading.core.degradation import EmpiricalFadeDegradation
from bess_trading.data.vintage import load_vintage_prices, resolve_vintage
from bess_trading.experiments.config import ExperimentConfig, load_config
from bess_trading.experiments.registry import build_degradation, register_degradation
from bess_trading.experiments.runner import battery_params, frame_sha256, load_prices, run_experiment
from bess_trading.experiments.store import list_runs, load_run
from bess_trading.experiments.sweep import parse_set, run_sweep, set_path

BASE = {
    "name": "tiny",
    "market": {"source": "synthetic", "start": "2025-01-01", "end": "2025-01-10"},
    "evaluator": {"type": "empirical", "params": {"full_dod_cycles_to_eol": 6000}},
    "strategies": [
        {"name": "pf", "kind": "perfect_foresight"},
        {"name": "oracle", "kind": "rolling", "forecaster": {"type": "oracle"}},
        {"name": "lag", "kind": "rolling", "forecaster": {"type": "lag_blend", "lags": {1: 0.5, 7: 0.5}}},
    ],
    "benchmark": "pf",
}


def cfg(**over) -> ExperimentConfig:
    d = json.loads(json.dumps(BASE))
    for path, v in over.items():
        set_path(d, path.replace("__", "."), v)
    return ExperimentConfig.model_validate(d)


# ------------------------------------------------------------------ validation
def test_demo_configs_validate():
    for f in ["demo_synthetic", "dk1_2024_2025", "no1_2024_2025"]:
        load_config(Path(__file__).parents[1] / "configs" / f"{f}.yaml")


@pytest.mark.parametrize(
    "path,value",
    [
        ("benchmark", "nope"),
        ("market.end", "2024-12-01"),
        ("market.source", "nordpool"),
        ("market.typo_key", 1),
        ("battery.rte", 1.5),
        ("strategies.lag.forecaster", None),
        ("strategies.oracle.name", "pf"),
        ("strategies.pf.name", "has space"),
    ],
)
def test_invalid_configs_rejected(path, value):
    with pytest.raises(ValidationError):
        cfg(**{path: value})


def test_csv_source_needs_path():
    with pytest.raises(ValidationError):
        cfg(market__source="csv")


# --------------------------------------------------------------------- hashing
def test_hash_fills_defaults_and_survives_yaml_roundtrip(tmp_path):
    c = cfg()
    assert c.hash8() == cfg(battery__rte=0.90).hash8()  # explicit default == omitted
    f = tmp_path / "c.yaml"
    f.write_text(yaml.safe_dump(c.resolved()))
    assert load_config(f).hash8() == c.hash8()
    assert cfg(battery__energy_mwh=4.0).hash8() != c.hash8()


def test_rte_maps_to_symmetric_efficiency():
    p = battery_params(cfg(battery__rte=0.81))
    assert p.eta_charge == pytest.approx(0.9) and p.round_trip_efficiency == pytest.approx(0.81)


# ---------------------------------------------------------- runner + cache
def test_run_dir_manifest_and_cache(tmp_path):
    c = cfg()
    d = run_experiment(c, tmp_path)
    assert d.name.endswith(f"_tiny_{c.hash8()}")
    for f in [
        "config.yaml",
        "manifest.json",
        "prices.parquet",
        "summary.parquet",
        "regret.parquet",
        "log.txt",
    ]:
        assert (d / f).exists(), f
    for s in ["pf", "oracle", "lag"]:
        assert (d / "daily" / f"{s}.parquet").exists() and (d / "dispatch" / f"{s}.parquet").exists()

    m = json.loads((d / "manifest.json").read_text())
    for k in ["git_sha", "git_dirty", "package_version", "python", "started_utc", "finished_utc",
              "duration_s", "data_vintage", "data_sha256", "config_hash"]:  # fmt: skip
        assert k in m, k
    assert m["data_sha256"] == frame_sha256(pd.read_parquet(d / "prices.parquet"))
    assert load_config(d / "config.yaml").hash8() == c.hash8()

    run = load_run(d)
    assert list(run.regret().index) == ["lag"]
    assert run.summary.loc["pf", "capture_%"] == pytest.approx(100)

    assert run_experiment(c, tmp_path) == d  # cache hit: nothing rewritten
    assert json.loads((d / "manifest.json").read_text())["started_utc"] == m["started_utc"]
    d2 = run_experiment(c, tmp_path, force=True)
    assert json.loads((d2 / "manifest.json").read_text())["started_utc"] != m["started_utc"]
    assert len(list_runs(tmp_path)) == len({d, d2})


def test_incomplete_run_is_not_reused(tmp_path):
    d = run_experiment(cfg(), tmp_path)
    (d / "manifest.json").unlink()
    assert (run_experiment(cfg(), tmp_path) / "manifest.json").exists()


def test_runner_matches_core(tmp_path):
    c = cfg()
    d = run_experiment(c, tmp_path)
    prices, _ = load_prices(c)
    bt = BacktestConfig(horizon_days=2, start="2025-01-01", end="2025-01-10")
    r = run_rolling_backtest(
        prices, battery_params(c), LagBlendForecaster({1: 0.5, 7: 0.5}), None,
        EmpiricalFadeDegradation(full_dod_cycles_to_eol=6000), bt,
    )  # fmt: skip
    assert load_run(d).summary.loc["lag", "net_eur"] == pytest.approx(r.daily["net_eur"].sum(), rel=1e-12)


# ----------------------------------------------------------------------- sweep
def test_sweep_cartesian(tmp_path):
    sets = dict(map(parse_set, ["battery.energy_mwh=1,2", "strategies.lag.planner.type=none,linear"]))
    out = run_sweep(cfg(), sets, tmp_path)
    idx = pd.read_parquet(out / "index.parquet")
    assert idx["run_dir"].nunique() == 4 and len(idx) == 4 * 3
    assert set(idx["battery.energy_mwh"]) == {1, 2}


def test_set_path_errors():
    with pytest.raises(KeyError):
        set_path(json.loads(json.dumps(BASE)), "strategies.missing.planner.type", "x")


# -------------------------------------------------------------------- registry
def test_registry_custom_and_unknown():
    @register_degradation("test_toy")
    class Toy(EmpiricalFadeDegradation):
        pass

    assert isinstance(build_degradation("test_toy", {}), Toy)
    with pytest.raises(KeyError, match="unknown"):
        build_degradation("no_such_model", {})


# -------------------------------------------------------------------- vintages
def _fake_vintage(data_dir, vid, months, price):
    objects = data_dir / "raw" / "NO_1" / "objects"
    objects.mkdir(parents=True, exist_ok=True)
    shas = {}
    for m in months:
        idx = pd.date_range(f"{m}-01", periods=24 * 31, freq="h", tz="Europe/Oslo").tz_convert("UTC")
        idx = idx[idx.tz_convert("Europe/Oslo").strftime("%Y-%m") == m]
        sha = f"{vid}{m}"
        pd.DataFrame({"price": float(price)}, index=idx).to_parquet(objects / f"{sha}.parquet")
        shas[m] = sha
    vdir = data_dir / "vintages" / "NO_1"
    vdir.mkdir(parents=True, exist_ok=True)
    (vdir / f"{vid}.json").write_text(json.dumps({"id": vid, "months": shas}))


def test_vintage_pin_and_latest(tmp_path):
    _fake_vintage(tmp_path, "20260101T000000Z", ["2024-01", "2024-02"], 10)
    _fake_vintage(tmp_path, "20260601T000000Z", ["2024-01"], 20)  # newer revision, shorter span
    df, vid = load_vintage_prices("NO_1", "2024-01-05", "2024-01-06", data_dir=tmp_path)
    assert vid == "20260601T000000Z" and (df["price_eur_mwh"] == 20).all() and len(df) == 2 * 96
    df, vid = load_vintage_prices("NO_1", "2024-01-05", "2024-01-06", "20260101T000000Z", tmp_path)
    assert (df["price_eur_mwh"] == 10).all()
    assert resolve_vintage("NO_1", "2024-01-20", "2024-02-10", data_dir=tmp_path)["id"] == "20260101T000000Z"
    with pytest.raises(ValueError, match="lacks"):
        resolve_vintage("NO_1", "2024-01-20", "2024-02-10", "20260601T000000Z", tmp_path)
    with pytest.raises(FileNotFoundError, match="bess fetch"):
        resolve_vintage("NO_1", "2024-03-01", "2024-03-02", data_dir=tmp_path)
