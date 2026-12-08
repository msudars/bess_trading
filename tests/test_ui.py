"""AppTest smoke tests: every page loads in demo mode against a fixture run dir."""

from pathlib import Path

import pytest
import yaml
from streamlit.testing.v1 import AppTest

from bess_trading.experiments.config import ExperimentConfig
from bess_trading.experiments.runner import run_experiment

UI = Path(__file__).parents[1] / "src" / "bess_trading" / "ui"
TINY = {
    "name": "tiny_ui",
    "market": {"source": "synthetic", "start": "2025-01-01", "end": "2025-01-16"},
    "evaluator": {"type": "empirical"},
    "strategies": [
        {"name": "pf", "kind": "perfect_foresight"},
        {"name": "oracle", "kind": "rolling", "forecaster": {"type": "oracle"}},
        {"name": "lag", "kind": "rolling", "forecaster": {"type": "lag_blend", "lags": {1: 0.5, 7: 0.5}}},
    ],
    "benchmark": "pf",
}


@pytest.fixture(scope="session")
def fixture_dirs(tmp_path_factory):
    root = tmp_path_factory.mktemp("ui")
    (root / "configs").mkdir()
    (root / "configs" / "tiny_ui.yaml").write_text(yaml.safe_dump(TINY))
    run_experiment(ExperimentConfig.model_validate(TINY), root / "runs")
    return root


@pytest.fixture(autouse=True)
def demo_env(monkeypatch, fixture_dirs):
    monkeypatch.delenv("ENTSOE_API_KEY", raising=False)
    monkeypatch.setenv("BESS_RUNS_DIR", str(fixture_dirs / "runs"))
    monkeypatch.setenv("BESS_CONFIGS_DIR", str(fixture_dirs / "configs"))
    monkeypatch.setenv("BESS_DATA_DIR", str(fixture_dirs / "data"))


def run_page(page: str) -> AppTest:
    at = AppTest.from_file(str(UI / "app.py"), default_timeout=120).run()  # registers st.navigation pages
    if page != "app.py":
        at.switch_page(page).run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def charts(at) -> int:
    return len(at.get("plotly_chart"))


def test_home():
    at = run_page("app.py")
    assert "Demo mode" in at.info[0].value
    assert len(at.dataframe) == 1


def test_market_explorer():
    at = run_page("views/1_Market_Explorer.py")
    assert charts(at) == 3  # price series, heatmap, spread
    assert len(at.dataframe) == 1
    at.sidebar.multiselect[0].set_value(["SE_4"]).run()
    assert not at.exception and charts(at) == 3
    at.sidebar.radio[0].set_value("ENTSO-E (local vintages)").run()  # no vintages -> warning, no crash
    assert not at.exception and "bess fetch" in at.warning[0].value


def test_run_experiment_validates():
    at = run_page("views/2_Run_Experiment.py")
    assert "Valid config" in at.success[0].value
    at.text_input(key="tiny_ui.name").set_value("has space").run()
    assert not at.exception and "invalid" in at.error[0].value
    at.sidebar.radio[0].set_value("Raw YAML").run()
    assert not at.exception and at.text_area(key="tiny_ui.raw").value.startswith("benchmark")


def test_run_experiment_launch(fixture_dirs):
    at = run_page("views/2_Run_Experiment.py")
    at.text_input(key="tiny_ui.name").set_value("tiny_ui_launch")
    at.button[0].click().run()
    job = at.session_state["job"]
    assert job["proc"].wait(timeout=300) == 0, Path(job["log"]).read_text()
    at.run()
    assert not at.exception
    assert any(e.value.startswith("Finished") for e in at.success)
    assert list((fixture_dirs / "runs").glob("*_tiny_ui_launch_*/manifest.json"))


def test_compare_runs():
    at = run_page("views/3_Compare_Runs.py")
    assert charts(at) == 3  # cumulative net, regret waterfall, scatter
    assert len(at.dataframe) == 1 and len(at.dataframe[0].value) == 3


def test_dispatch_inspector():
    at = run_page("views/4_Dispatch_Inspector.py")
    assert charts(at) == 1 and len(at.dataframe) == 1
    w0 = at.date_input(key="week").value
    at.button[1].click().run()  # next week
    assert not at.exception and at.date_input(key="week").value > w0
    at.sidebar.selectbox(key="dispatch_strategy").set_value("pf").run()  # PF has no forecast column
    assert not at.exception


@pytest.mark.parametrize("page", ["views/3_Compare_Runs.py", "views/4_Dispatch_Inspector.py", "app.py"])
def test_empty_runs_dir(page, monkeypatch, tmp_path):
    monkeypatch.setenv("BESS_RUNS_DIR", str(tmp_path))
    at = run_page(page)
    assert any("No runs" in e.value for e in at.info)
