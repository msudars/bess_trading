.PHONY: setup test lint fmt ui demo

setup:
	uv sync --all-extras
	uv run pre-commit install

test:
	uv run pytest -m "not live"

lint:
	uv run ruff check .
	uv run ruff format --check .

fmt:
	uv run ruff check --fix .
	uv run ruff format .

# switch to `uv run bess run configs/demo_synthetic.yaml` once the CLI lands (M2)
demo:
	uv run python scripts/run_backtest.py --synthetic DK1

# works once the UI lands (M3)
ui:
	uv run streamlit run src/bess_trading/ui/app.py
