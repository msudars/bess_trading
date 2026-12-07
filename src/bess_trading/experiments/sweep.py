"""Cartesian parameter sweeps: each combination of `--set path=v1,v2` overrides is one run."""

import hashlib
import itertools
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

from .config import ExperimentConfig
from .runner import run_experiment


def parse_set(arg: str) -> tuple[str, list]:
    """`battery.energy_mwh=1,2,4` -> ("battery.energy_mwh", [1, 2, 4]); values parsed as YAML scalars."""
    path, _, vals = arg.partition("=")
    if not path or not vals:
        raise ValueError(f"expected path=v1,v2,..., got {arg!r}")
    return path.strip(), [yaml.safe_load(v) for v in vals.split(",")]


def set_path(d: dict, path: str, value) -> None:
    """Set a dotted path in a config dict. A list of named items (strategies) is indexed by `name`."""
    *parents, leaf = path.split(".")
    node = d
    for key in parents:
        if isinstance(node, list):
            node = next((x for x in node if x.get("name") == key), None)
            if node is None:
                raise KeyError(f"{path}: no list item named {key!r}")
        else:
            node = node.setdefault(key, {})
    if isinstance(node, list):
        raise KeyError(f"{path}: cannot set a whole list item")
    node[leaf] = value


def run_sweep(
    cfg: ExperimentConfig,
    sets: dict[str, list],
    runs_dir: str | Path = "runs",
    data_dir: str | Path = "data",
    force: bool = False,
) -> Path:
    """Run every combination; write runs/sweeps/<id>/index.parquet (one row per combination x strategy)."""
    paths = list(sets)
    combos = list(itertools.product(*sets.values()))
    variants = []
    for combo in combos:  # validate all before running any
        d = cfg.resolved()
        for p, v in zip(paths, combo, strict=True):
            set_path(d, p, v)
        variants.append(ExperimentConfig.model_validate(d))

    rows = []
    for combo, v in zip(combos, variants, strict=True):
        run_dir = run_experiment(v, runs_dir, data_dir, force)
        summ = pd.read_parquet(run_dir / "summary.parquet").reset_index()
        for p, val in zip(paths, combo, strict=True):
            summ[p] = val
        summ["run_dir"] = str(run_dir)
        rows.append(summ)

    key = json.dumps({"base": cfg.hash8(), "sets": sets}, sort_keys=True, default=str)
    sid = f"{datetime.now(UTC):%Y%m%d-%H%M}_{cfg.name}_{hashlib.sha256(key.encode()).hexdigest()[:8]}"
    out = Path(runs_dir) / "sweeps" / sid
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_parquet(out / "index.parquet")
    (out / "sweep.yaml").write_text(
        yaml.safe_dump({"base_config": cfg.resolved(), "sets": sets}, sort_keys=False)
    )
    return out
