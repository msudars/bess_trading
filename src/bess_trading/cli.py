"""`bess` command line."""

import logging
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from dotenv import load_dotenv

app = typer.Typer(no_args_is_help=True, add_completion=False)
RunsDir = Annotated[Path, typer.Option(help="where run directories live")]
DataDir = Annotated[Path, typer.Option(help="raw data cache and vintages")]


@app.callback()
def _setup():
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)


@app.command()
def fetch(
    zone: Annotated[str, typer.Option()],
    start: Annotated[str, typer.Option()],
    end: Annotated[str, typer.Option()],
    data_dir: DataDir = Path("data"),
):
    """Download ENTSO-E day-ahead prices as a new immutable data vintage."""
    from .data.vintage import fetch_vintage

    vid = fetch_vintage(zone, start, end, data_dir)
    typer.echo(f"vintage {vid} -> {data_dir / 'vintages' / zone / (vid + '.json')}")


@app.command()
def run(
    config: Path,
    force: Annotated[bool, typer.Option(help="rerun even if a matching run exists")] = False,
    runs_dir: RunsDir = Path("runs"),
    data_dir: DataDir = Path("data"),
):
    """Run an experiment config; reuses an existing run with the same config and data."""
    from .experiments.config import load_config
    from .experiments.runner import run_experiment

    run_dir = run_experiment(load_config(config), runs_dir, data_dir, force)
    summ = pd.read_parquet(run_dir / "summary.parquet")
    cols = ["revenue_eur", "deg_value_eur", "net_eur", "efc_per_day", "soh_end", "forecast_mae", "capture_%"]
    typer.echo(summ[cols].round(2).to_string())
    typer.echo(f"\n{run_dir}")


@app.command()
def sweep(
    config: Path,
    set_: Annotated[list[str], typer.Option("--set", help="path=v1,v2,... (repeatable; cartesian product)")],
    force: bool = False,
    runs_dir: RunsDir = Path("runs"),
    data_dir: DataDir = Path("data"),
):
    """Run every combination of the --set values."""
    from .experiments.config import load_config
    from .experiments.sweep import parse_set, run_sweep

    out = run_sweep(load_config(config), dict(parse_set(s) for s in set_), runs_dir, data_dir, force)
    typer.echo(out / "index.parquet")


@app.command("list")
def list_(runs_dir: RunsDir = Path("runs")):
    """Table of completed runs."""
    from .experiments.store import list_runs

    tab = list_runs(runs_dir)
    typer.echo(tab.drop(columns="path").round(0).to_string(index=False) if len(tab) else "no runs")


@app.command()
def ui():
    """Launch the Streamlit interface."""
    app_py = Path(__file__).parent / "ui" / "app.py"
    if not app_py.exists():
        typer.echo("UI not built yet (PLAN M3)", err=True)
        raise typer.Exit(1)
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_py), "--theme.primaryColor", "#257de0"]
    raise typer.Exit(subprocess.call(cmd))


if __name__ == "__main__":
    app()
