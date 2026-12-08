"""Run Experiment: pick a config, edit (form or raw YAML), validate, launch `bess run` in a subprocess."""

import subprocess
import sys
import types
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal, Union, get_args, get_origin

import streamlit as st
import yaml
from pydantic import BaseModel, ValidationError

from bess_trading.experiments.config import BacktestSettings, BatteryConfig, ExperimentConfig, MarketConfig
from bess_trading.ui.components import (
    _runs_table,
    configs_dir,
    data_dir,
    demo_mode,
    empty_state,
    page_header,
    runs_dir,
)

page_header("Run Experiment", "Edit a config, validate it, and run it as a background `bess run`.")
UI_DIR = runs_dir() / "_ui"  # no manifest.json inside, so never listed as a run

configs = sorted(configs_dir().glob("*.yaml"))
if not configs:
    empty_state(f"No configs in `{configs_dir()}`.")
    st.stop()
names = [c.stem for c in configs]
default = names.index("demo_synthetic") if demo_mode() and "demo_synthetic" in names else 0
picked = st.sidebar.selectbox("Config", names, index=default)
base = yaml.safe_load((configs_dir() / f"{picked}.yaml").read_text())
edit_mode = st.sidebar.radio("Edit as", ["Form", "Raw YAML"], horizontal=True)


def _widget(model: type[BaseModel], field: str, value, key: str):
    """One input per pydantic field, chosen from its annotation."""
    ann = model.model_fields[field].annotation
    args = [a for a in get_args(ann) if a is not type(None)]
    optional = get_origin(ann) in (Union, types.UnionType) and type(None) in get_args(ann)
    typ = args[0] if optional else ann
    label = field
    if get_origin(typ) is Literal:
        opts = list(get_args(typ))
        return st.selectbox(label, opts, index=opts.index(value) if value in opts else 0, key=key)
    if typ is bool:
        return st.checkbox(label, value=bool(value), key=key)
    if typ is date:
        return st.date_input(label, value=date.fromisoformat(str(value)), key=key)
    if typ is int and not optional:
        return int(st.number_input(label, value=int(value), step=1, key=key))
    if typ is float and not optional:
        return float(st.number_input(label, value=float(value), format="%g", key=key))
    raw = st.text_input(label, value="" if value is None else str(value), key=key, help="empty = not set")
    if raw.strip() == "":
        return None
    return float(raw) if typ is float else raw


def section_form(title: str, model: type[BaseModel], values: dict) -> dict:
    st.markdown(f"**{title}**")
    cols = st.columns(3)
    out = {}
    for i, (field, info) in enumerate(model.model_fields.items()):
        if field not in values and info.is_required():
            continue
        with cols[i % 3]:
            out[field] = _widget(
                model, field, values.get(field, info.default), key=f"{picked}.{title}.{field}"
            )
    return out


if edit_mode == "Form":
    cfg_dict = {"name": st.text_input("name", base["name"], key=f"{picked}.name")}
    for title, model in [
        ("market", MarketConfig),
        ("battery", BatteryConfig),
        ("backtest", BacktestSettings),
    ]:
        cfg_dict[title] = section_form(title, model, base.get(title, {}))
    rest = {k: base[k] for k in ("evaluator", "strategies", "benchmark") if k in base}
    rest_text = st.text_area(
        "evaluator, strategies, benchmark (YAML)", yaml.safe_dump(rest, sort_keys=False), height=260,
        key=f"{picked}.rest",
    )  # fmt: skip
    try:
        cfg_dict.update(yaml.safe_load(rest_text) or {})
    except yaml.YAMLError as e:
        st.error(f"YAML error: {e}")
        st.stop()
else:
    text = st.text_area(
        "Config (YAML)", (configs_dir() / f"{picked}.yaml").read_text(), height=520, key=f"{picked}.raw"
    )
    try:
        cfg_dict = yaml.safe_load(text) or {}
    except yaml.YAMLError as e:
        st.error(f"YAML error: {e}")
        st.stop()

try:
    cfg = ExperimentConfig.model_validate(cfg_dict)
except ValidationError as e:
    st.error(
        "Config is invalid:\n\n"
        + "\n".join(f"- `{'.'.join(map(str, x['loc']))}`: {x['msg']}" for x in e.errors())
    )
    st.stop()
st.success(
    f"Valid config `{cfg.name}` (hash `{cfg.hash8()}`), {len(cfg.strategies)} strategies.",
    icon=":material/check_circle:",
)
if cfg.market.source == "entsoe" and demo_mode():
    st.warning(
        "This config needs ENTSO-E data. Without ENTSOE_API_KEY it only runs if a local vintage exists."
    )

force = st.checkbox("Force rerun (ignore a cached run with the same config and data)")
job = st.session_state.get("job")
running = job is not None and job["proc"].poll() is None
if st.button("Launch run", type="primary", disabled=running):
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    for d in ("configs", "jobs"):
        (UI_DIR / d).mkdir(parents=True, exist_ok=True)
    cfg_path = UI_DIR / "configs" / f"{cfg.name}_{cfg.hash8()}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg.resolved(), sort_keys=False))
    log_path = UI_DIR / "jobs" / f"{stamp}_{cfg.name}.log"
    cmd = [sys.executable, "-m", "bess_trading.cli", "run", str(cfg_path),
           "--runs-dir", str(runs_dir()), "--data-dir", str(data_dir())] + (["--force"] if force else [])  # fmt: skip
    with open(log_path, "w") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    st.session_state["job"] = job = {"proc": proc, "log": log_path, "name": cfg.name, "seen_done": False}
    running = True


@st.fragment(run_every=2 if running else None)
def job_status():
    job = st.session_state.get("job")
    if job is None:
        return
    st.subheader("Run status")
    rc = job["proc"].poll()
    lines = Path(job["log"]).read_text().splitlines() if Path(job["log"]).exists() else []
    if rc is None:
        st.info(f"Running `{job['name']}` …", icon=":material/hourglass_top:")
    elif rc == 0:
        run_dir = Path(lines[-1].strip()) if lines else None
        st.success(f"Finished: `{run_dir}`", icon=":material/check_circle:")
        if run_dir and (run_dir / "manifest.json").exists():
            st.session_state["last_run_id"] = run_dir.name
            c1, c2 = st.columns(2)
            c1.page_link(
                "views/3_Compare_Runs.py", label="Open in Compare Runs", icon=":material/leaderboard:"
            )
            c2.page_link(
                "views/4_Dispatch_Inspector.py", label="Open in Dispatch Inspector", icon=":material/search:"
            )
    else:
        st.error(f"Run failed (exit code {rc}). See the log below.", icon=":material/error:")
    st.code("\n".join(lines[-30:]) or "(no output yet)", language="text")
    if rc is not None and not job["seen_done"]:  # stop polling: one full rerun with run_every=None
        job["seen_done"] = True
        _runs_table.clear()
        st.rerun()


job_status()
