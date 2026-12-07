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

demo:
	uv run bess run configs/demo_synthetic.yaml

# works once the UI lands (M3)
ui:
	uv run bess ui
