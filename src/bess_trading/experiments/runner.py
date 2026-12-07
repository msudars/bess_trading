"""Config -> runs/<YYYYMMDD-HHMM>_<name>_<cfghash8>/ (see PLAN.md M2.3 for the layout).

manifest.json is written last: a run dir without it is incomplete and never reused.
"""

import hashlib
import json
import logging
import platform
import shutil
import subprocess
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import yaml

from ..core.backtest import BacktestConfig, run_perfect_foresight, run_rolling_backtest
from ..core.battery import BatteryParams
from ..core.metrics import compare, regret_decomposition
from ..core.timeutils import MARKET_TZ
from ..data import load_prices_csv, synthetic_day_ahead_prices
from ..data.vintage import load_vintage_prices
from .config import ExperimentConfig
from .registry import build_degradation, build_forecaster

log = logging.getLogger("bess_trading.runner")


def load_prices(cfg: ExperimentConfig, data_dir: str | Path = "data") -> tuple[pd.DataFrame, str | None]:
    """Price frame from `warmup_days` before start through end, and the data vintage id (entsoe only)."""
    m = cfg.market
    pre = m.start - pd.Timedelta(days=m.warmup_days)
    if m.source == "synthetic":
        return synthetic_day_ahead_prices(
            str(pre), str(m.end), seed=m.synthetic_seed, style=m.synthetic_style
        ), None
    if m.source == "csv":
        df = load_prices_csv(m.csv_path)
        lo = pd.Timestamp(pre, tz=MARKET_TZ)
        hi = pd.Timestamp(m.end, tz=MARKET_TZ) + pd.Timedelta(days=1)
        return df.loc[(df.index >= lo) & (df.index < hi)], None
    return load_vintage_prices(m.zone, pre, m.end, m.vintage, data_dir)


def frame_sha256(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes()).hexdigest()


def battery_params(cfg: ExperimentConfig) -> BatteryParams:
    b = cfg.battery.model_dump()
    eta = b.pop("rte") ** 0.5
    return BatteryParams(eta_charge=eta, eta_discharge=eta, **b)


def find_cached(runs_dir: Path, cfg: ExperimentConfig, data_sha: str) -> Path | None:
    for d in sorted(runs_dir.glob(f"*_{cfg.name}_{cfg.hash8()}"), reverse=True):
        mf = d / "manifest.json"
        if mf.exists() and json.loads(mf.read_text())["data_sha256"] == data_sha:
            return d
    return None


def _git() -> tuple[str | None, bool | None]:
    here = Path(__file__).parent
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, check=True
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=here, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return sha.stdout.strip(), bool(dirty.stdout.strip())


def run_strategy(s, prices, params, cfg: ExperimentConfig, bt: BacktestConfig):
    # fresh model instances per strategy: stateful evaluators must not share history
    planner = build_degradation(s.planner.type, s.planner.kwargs())
    evaluator = build_degradation(cfg.evaluator.type, cfg.evaluator.kwargs())
    if s.kind == "perfect_foresight":
        return run_perfect_foresight(prices, params, planner, evaluator, bt, name=s.name)
    fc = build_forecaster(s.forecaster.type, s.forecaster.kwargs())
    return run_rolling_backtest(prices, params, fc, planner, evaluator, bt, name=s.name)


def regret_table(cfg: ExperimentConfig, results: dict) -> pd.DataFrame | None:
    """Horizon/forecast-loss split for every rolling forecast strategy (needs a full PF and a rolling oracle)."""
    kinds = {s.name: s for s in cfg.strategies}
    pf = [n for n, s in kinds.items() if s.kind == "perfect_foresight"]
    oracle = [n for n, s in kinds.items() if s.kind == "rolling" and s.forecaster.type == "oracle"]
    if not pf or not oracle:
        return None
    pf_name = cfg.benchmark if cfg.benchmark in pf else pf[0]
    rows = {
        n: regret_decomposition(results[pf_name], results[oracle[0]], results[n])
        for n, s in kinds.items()
        if s.kind == "rolling" and s.forecaster.type != "oracle"
    }
    if not rows:
        return None
    tab = pd.DataFrame(rows).T.rename_axis("strategy")
    tab["bound_strategy"], tab["oracle_strategy"] = pf_name, oracle[0]
    return tab


def run_experiment(
    cfg: ExperimentConfig, runs_dir: str | Path = "runs", data_dir: str | Path = "data", force: bool = False
) -> Path:
    runs_dir = Path(runs_dir)
    t0 = time.perf_counter()
    started = datetime.now(UTC)
    prices, vintage = load_prices(cfg, data_dir)
    data_sha = frame_sha256(prices)
    if not force and (hit := find_cached(runs_dir, cfg, data_sha)):
        log.info("cache hit: %s", hit)
        return hit

    run_dir = runs_dir / f"{started:%Y%m%d-%H%M}_{cfg.name}_{cfg.hash8()}"
    if run_dir.exists():  # --force within the same minute
        shutil.rmtree(run_dir)
    (run_dir / "daily").mkdir(parents=True)
    (run_dir / "dispatch").mkdir()
    handler = logging.FileHandler(run_dir / "log.txt")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    try:
        log.info(
            "run %s: %d quarter-hours, %s .. %s", run_dir.name, len(prices), prices.index[0], prices.index[-1]
        )
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.resolved(), sort_keys=False))
        prices.to_parquet(run_dir / "prices.parquet")

        params = battery_params(cfg)
        b = cfg.backtest
        bt = BacktestConfig(
            horizon_days=b.horizon_days,
            terminal_soc_frac=b.terminal_soc_frac,
            prevent_simultaneous=b.prevent_simultaneous,
            enforce_hourly_blocks=b.enforce_hourly_blocks,
            start=str(cfg.market.start),
            end=str(cfg.market.end),
        )
        results = {}
        for s in cfg.strategies:
            t = time.perf_counter()
            r = results[s.name] = run_strategy(s, prices, params, cfg, bt)
            r.daily.to_parquet(run_dir / "daily" / f"{s.name}.parquet")
            r.dispatch.to_parquet(run_dir / "dispatch" / f"{s.name}.parquet")
            log.info(
                "  %-24s %6.1fs  net %.0f EUR", s.name, time.perf_counter() - t, r.daily["net_eur"].sum()
            )

        compare(list(results.values()), benchmark=cfg.benchmark).to_parquet(run_dir / "summary.parquet")
        if (reg := regret_table(cfg, results)) is not None:
            reg.to_parquet(run_dir / "regret.parquet")

        sha, dirty = _git()
        manifest = {
            "run_id": run_dir.name,
            "name": cfg.name,
            "config_hash": cfg.hash8(),
            "git_sha": sha,
            "git_dirty": dirty,
            "package_version": version("bess-trading"),
            "python": platform.python_version(),
            "started_utc": started.isoformat(),
            "finished_utc": datetime.now(UTC).isoformat(),
            "duration_s": round(time.perf_counter() - t0, 2),
            "data_source": cfg.market.source,
            "data_vintage": vintage,
            "data_sha256": data_sha,
        }
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        log.info("done in %.1fs", manifest["duration_s"])
    finally:
        log.removeHandler(handler)
        handler.close()
    return run_dir
