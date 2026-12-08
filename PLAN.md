# PLAN: bess-trading repo + visual interface

This file is the build plan for Claude Code. Read it together with `CLAUDE.md`
(conventions and invariants). Work **one milestone at a time**. After each
milestone: run the checks listed, commit, and stop with a short summary of what
changed, what was verified, and any open questions.

---

## 0. Context

A research platform for **degradation-aware battery (BESS) trading**. It
simulates a battery trading in European power markets on public prices, and
scores strategies net of battery ageing. The owner's own SOH/voltage
forecasting models plug in as the "true" ageing model.

The repo already contains a working, tested Phase 1–2 core in `bess_trading/`:

| Module | What it does |
|---|---|
| `data.py` | ENTSO-E day-ahead loader (monthly parquet cache), CSV loader, synthetic generator; everything on a 15-min UTC grid |
| `battery.py` | `BatteryParams`, `BatteryState` (SOC window shrinks with SOH) |
| `optimizer.py` | Dispatch LP (cvxpy + HiGHS); optional MILP to forbid simultaneous charge/discharge; hourly-block constraints before 2025-10-01 |
| `forecast.py` | Forecaster interface; `LagBlendForecaster` (persistence, weekly blends); `PerfectForesight` flag |
| `degradation.py` | Planning vs evaluation roles; `NoDegradation`, `LinearThroughputDegradation`, `EmpiricalFadeDegradation` (rainflow), `SOHForecasterDegradation` adapter with probe-derived planning cost |
| `backtest.py` | `run_perfect_foresight`, `run_rolling_backtest` (strict info set: forecaster sees prices ≤ D-1) |
| `metrics.py` | Summary, comparison, regret decomposition (horizon loss vs forecast loss) |
| `plots.py` | Matplotlib diagnostics (to be superseded by the UI) |
| `scripts/run_backtest.py` | CLI for the standard comparison |
| `examples/plug_in_soh_model.py` | Template for plugging in an SOH model |
| `tests/test_core.py` | 12 tests: physics, no-lookahead, bound ordering, DST, rainflow, adapter |

**Do not rewrite this core.** Move it into the new layout, keep its behaviour
identical (protected by golden tests in M1), and build around it.

## 1. Goal and scope

**In scope**
- A clean, reproducible Python repo (uv, src layout, CI, pre-commit).
- Experiments defined as YAML configs; every run saved as a self-describing artifact.
- A CLI: fetch data, run, sweep, list, launch UI.
- A **Streamlit + Plotly** visual interface to explore markets, launch runs,
  compare strategies, inspect dispatch, and study degradation.
- Clean extension points for the next phases: SOH-model plug-in (Phase 3),
  reserve markets such as FCR-D (Phase 4).

**Out of scope (don't build)**
- React/JS frontend, auth, multi-user, cloud deployment, databases.
- Live trading or any connection to real market APIs other than reading public data.
- Implementing intraday, imbalance or FCR markets (only define the interface, M5).

**Why Streamlit:** single language, fast to iterate, the owner can extend it,
and Streamlit has a testing harness (`streamlit.testing.v1.AppTest`). If this
ever becomes a product, the run-artifact boundary (UI only reads run
directories) makes a later FastAPI + React rewrite straightforward. Keep that
boundary strict.

## 2. Target layout

```
bess-trading/
├─ pyproject.toml            # uv-managed; deps + optional groups [ui], [dev]
├─ uv.lock
├─ .python-version           # 3.12
├─ .env.example              # ENTSOE_API_KEY=
├─ .gitignore                # data/, runs/, .env, caches
├─ .pre-commit-config.yaml   # ruff (lint+format), end-of-file, trailing ws
├─ .github/workflows/ci.yml  # uv sync, ruff, pytest (no live tests)
├─ Makefile                  # setup, test, lint, ui, demo
├─ README.md
├─ CLAUDE.md
├─ PLAN.md
├─ configs/
│  ├─ demo_synthetic.yaml    # runs offline, used by CI and UI demo mode
│  ├─ dk1_2024_2025.yaml
│  └─ no1_2024_2025.yaml
├─ src/bess_trading/
│  ├─ __init__.py
│  ├─ core/                  # seed modules moved here, behaviour unchanged
│  │  ├─ battery.py  optimizer.py  forecast.py  degradation.py
│  │  ├─ backtest.py  metrics.py  timeutils.py
│  ├─ data/
│  │  ├─ entsoe.py  synthetic.py  csv.py  vintage.py
│  ├─ experiments/
│  │  ├─ config.py           # pydantic models for YAML
│  │  ├─ registry.py         # name -> class for forecasters / degradation models
│  │  ├─ runner.py           # config -> runs/<run_id>/
│  │  ├─ sweep.py
│  │  └─ store.py            # list/load runs (the ONLY thing the UI imports for results)
│  ├─ markets/               # M5: interface only
│  │  └─ base.py
│  ├─ cli.py                 # typer app, entry point `bess`
│  └─ ui/
│     ├─ app.py              # streamlit entry
│     ├─ theme.py            # palette, plotly template
│     ├─ components.py       # shared widgets/charts
│     └─ pages/
│        ├─ 1_Market_Explorer.py
│        ├─ 2_Run_Experiment.py
│        ├─ 3_Compare_Runs.py
│        ├─ 4_Dispatch_Inspector.py
│        ├─ 5_Degradation.py
│        └─ 6_Sensitivity.py
├─ examples/plug_in_soh_model.py
├─ notebooks/quickstart.ipynb
├─ tests/
│  ├─ test_core.py           # seed tests (unchanged)
│  ├─ test_golden.py         # M1
│  ├─ test_config_runner.py  # M2
│  ├─ test_entsoe_live.py    # @pytest.mark.live, skipped without key
│  └─ test_ui.py             # AppTest smoke tests (M3+)
├─ data/                     # gitignored: raw cache + vintages
└─ runs/                     # gitignored: run artifacts
```

## 3. Milestones

### M0 — Scaffold the repo
1. `git init` if needed. Create the layout above. Move seed modules into
   `src/bess_trading/core/` and `src/bess_trading/data/`, and fix imports. Keep
   a thin re-export in `bess_trading/__init__.py` so `from bess_trading import ...`
   still works.
2. `pyproject.toml` with uv. Runtime deps: numpy, pandas, cvxpy, highspy,
   entsoe-py, pyarrow, pydantic>=2, pyyaml, typer, python-dotenv. `[ui]`:
   streamlit, plotly. `[dev]`: pytest, ruff, pre-commit, nbmake (optional).
   Pin lower bounds only.
3. ruff config (line length 110, py312), pre-commit, GitHub Actions CI
   (ubuntu, uv, `ruff check`, `ruff format --check`, `pytest -m "not live"`).
4. Makefile targets: `setup`, `test`, `lint`, `fmt`, `ui`, `demo`.

**Done when:** `uv run pytest -m "not live"` passes the 12 seed tests;
`uv run ruff check .` is clean; the CI workflow file is valid. Commit:
`chore: scaffold repo and move seed core`.

### M1 — Lock behaviour (golden tests) and performance
1. `tests/test_golden.py`: run the standard 6-strategy comparison on
   `synthetic_day_ahead_prices("2025-01-01","2025-03-31", seed=0, style="DK1")`
   and the empirical evaluator. Snapshot the summary table to
   `tests/golden/synthetic_q1.json`, and assert rel. tolerance 1e-6 on revenue,
   net, EFC and SOH. Regenerate golden files only through an explicit
   `pytest --update-golden` flag, and say so in the commit message when you do.
2. Optional speed-up: cache compiled cvxpy problems per horizon length with
   `cp.Parameter` for prices, SOC0, deg cost and usable energy. Only keep this
   if the golden test still passes and a 1-year rolling run is ≥2× faster.
   Report timings before and after.

**Done when:** golden test passes; timings reported. Commit: `test: golden regression for core`.

### M2 — Configs, run registry, CLI, data vintages
1. **Config (pydantic v2)**, loaded from YAML. Example `configs/demo_synthetic.yaml`:
   ```yaml
   name: demo_synthetic
   market:
     source: synthetic        # entsoe | synthetic | csv
     zone: DK_1
     synthetic_style: DK1     # DK1 | NO1
     start: 2025-01-01
     end: 2025-06-30
     warmup_days: 8
   battery:
     power_mw: 1.0
     energy_mwh: 2.0
     rte: 0.90
     soc_min: 0.05
     soc_max: 0.95
     grid_fee_charge_eur_mwh: 0.0
     replacement_cost_eur_per_mwh: 250000
     eol_soh: 0.80
   backtest:
     horizon_days: 2
     prevent_simultaneous: false
     enforce_hourly_blocks: true
   evaluator: {type: empirical, params: {full_dod_cycles_to_eol: 6000, dod_exponent: 1.5}}
   strategies:
     - {name: pf_full,     kind: perfect_foresight, planner: {type: none}}
     - {name: oracle,      kind: rolling, forecaster: {type: oracle},      planner: {type: none}}
     - {name: persistence, kind: rolling, forecaster: {type: lag_blend, lags: {1: 1.0}}, planner: {type: none}}
     - {name: lag17,       kind: rolling, forecaster: {type: lag_blend, lags: {1: 0.5, 7: 0.5}}, planner: {type: none}}
     - {name: lag17_lin,   kind: rolling, forecaster: {type: lag_blend, lags: {1: 0.5, 7: 0.5}},
        planner: {type: linear, params: {cycle_life_efc: 6000}}}
   benchmark: pf_full
   ```
2. **Registry:** `@register_forecaster("lag_blend")` and `@register_degradation("linear")`
   decorators. Config `type:` strings resolve through the registry. A user's
   SOH model registers the same way (see M5).
3. **Runner:** `run_experiment(config) -> run_dir`. Layout:
   ```
   runs/<YYYYMMDD-HHMM>_<name>_<cfghash8>/
     config.yaml          # fully resolved (defaults filled)
     manifest.json        # git sha + dirty flag, package version, python, timestamps,
                          # data vintage id + sha256 of the price frame, run duration
     prices.parquet       # exact prices used
     summary.parquet      # one row per strategy (metrics.summarize + capture_%)
     regret.parquet       # decomposition vs benchmark (when oracle + forecast present)
     daily/<strategy>.parquet
     dispatch/<strategy>.parquet
     log.txt
   ```
   If a run directory with the same config hash and data hash exists, reuse
   it unless `--force` is given.
4. **Data vintages:** on fetch, store raw monthly parquet plus a
   `data/vintages/<zone>/<fetch_ts>.json` listing files and hashes. A config can
   pin `market.vintage: <id>`. Unpinned means "latest", and the resolved id is
   written to the manifest. Purpose: results stay reproducible after ENTSO-E
   revises data, and it prepares for archiving *forecast* vintages later.
5. **CLI (typer)**, entry point `bess`:
   - `bess fetch --zone NO_1 --start 2024-01-01 --end 2025-12-31`
   - `bess run configs/dk1_2024_2025.yaml [--force]`
   - `bess sweep configs/x.yaml --set battery.energy_mwh=1,2,4 --set strategies.lag17_lin.planner.params.cost_multiplier=0,0.5,1,2`
     (cartesian product; each combination is a run; writes `runs/sweeps/<id>/index.parquet`)
   - `bess list` (table of runs: name, date, zone, strategies, best net)
   - `bess ui` (launches streamlit)
6. **Live ENTSO-E smoke test** (`@pytest.mark.live`, skipped without
   `ENTSOE_API_KEY`). Fetch one week before and one week after 2025-10-01 for
   NO_1. Assert 96 values per normal day on the 15-min grid, `native_res_min`
   switches 60→15 at the boundary, and no NaNs. The ENTSO-E loader has
   **never been run against the live API**: expect to fix parsing (mixed
   resolution, curve compression, timezone) here.

**Done when:** `bess run configs/demo_synthetic.yaml` produces a complete run
dir; rerunning is a cache hit; `bess sweep` with 2×2 values produces 4 runs and
an index; tests in `test_config_runner.py` cover config validation, hashing,
cache reuse and manifest fields. Commit per logical piece.

### M3 — Streamlit MVP (pages 1–4)
General:
- The UI reads results **only** through `experiments/store.py`. It never imports
  optimizer/backtest internals, except Run Experiment, which calls the runner in
  a **subprocess** (`bess run ...`) so the UI never blocks or crashes on a long
  run. Show the tail of `log.txt` while it runs.
- **Demo mode:** if `ENTSOE_API_KEY` is missing, show a banner, default to
  synthetic data, and make sure every page still works. CI tests run in demo mode.
- Use `st.cache_data` for loading parquet. Use sidebar filters in a consistent
  order (zone → date range → runs/strategies).
- Charts are Plotly with the template in `ui/theme.py` (see §4).

Pages:
1. **Market Explorer** (also a learning tool for how the markets behave)
   - Zone multiselect (NO_1–NO_5, SE_1–SE_4, DK_1, DK_2, FI, DE_LU) and date range.
   - Price time series (step line), one zone or overlay of up to 4.
   - Heatmap: hour-of-day (or quarter-hour) × date, sequential single-hue scale.
   - **Daily arbitrage spread** distribution: for each day, the mean of the top-k
     minus the bottom-k quarter-hour prices, with k = battery duration × 4.
     This approximates what a k/4-hour battery could capture before losses. Show
     it by zone as box plots or ECDFs.
   - Table per zone: mean price, std, % negative quarter-hours, median daily spread.
2. **Run Experiment**
   - Pick a config from `configs/`, edit it in a form generated from the pydantic
     model (with a raw YAML editor fallback), validate, launch.
   - Run status, log tail, link to results when done.
3. **Compare Runs**
   - Select runs and strategies across runs.
   - Summary table (net EUR, net EUR/MW/yr, EFC/day, revenue per MWh
     discharged, SOH end, capture %), sortable, with CSV download.
   - Cumulative net revenue lines (legend plus hover; direct end labels when ≤4 series).
   - Regret waterfall: bound → −horizon loss → −forecast loss → realized.
   - Scatter: EFC/day vs revenue per MWh discharged, one point per strategy.
4. **Dispatch Inspector**
   - Pick run → strategy → week (date picker, prev/next buttons).
   - Three stacked panels with a shared x-axis (separate y-axes, never dual axis):
     price (realized + forecast used), net power (MW, + = discharge), SOC (% usable).
   - Day-level table: revenue, planned vs realized, EFC, planning cost, forecast MAE.

**Done when:** `bess ui` runs locally; `tests/test_ui.py` uses `AppTest` to load
each page in demo mode with a fixture run dir and asserts no exceptions and
that key elements are present; CI green. Take screenshots of each page
(headless browser, e.g. Playwright, if available), look at them, and fix
overlaps or empty states before calling the milestone done.

### M4 — Degradation and Sensitivity pages
5. **Degradation**
   - SOH over time per strategy (from the evaluator).
   - Planning cost (EUR/MWh) over time, which shows the probe adapting.
   - EFC per day; DoD histogram from rainflow on the SOC trajectory.
   - Revenue vs degradation value per month (grouped bars, single axis), and net.
   - Note on the page: calendar ageing is excluded from strategy cost (shown separately).
6. **Sensitivity**
   - Load a sweep index. Heatmap of net EUR (or capture %) over two swept
     parameters; line chart over one parameter with a series per strategy.
   - Typical sweeps to ship as configs: battery duration (1/2/4 h) × zone
     (DK_1, SE_4, NO_1); planner cost multiplier (0, 0.5, 1, 1.5, 2) under a fixed evaluator.

**Done when:** pages work on demo sweep data and are covered by AppTest smoke
tests; screenshots reviewed.

### M5 — Extension points (interfaces, minimal implementations)
1. **SOH model plug-in:** document and test registering an external model:
   ```python
   from bess_trading.experiments.registry import register_degradation


   @register_degradation("my_soh_model")
   class MySOH(SOHForecasterDegradation): ...
   ```
   Configs can then use `evaluator: {type: my_soh_model, params: {...}}`.
   Support loading a plugin module by path (`plugins: [path/to/my_model.py]`
   in the config). Move `examples/plug_in_soh_model.py` onto this mechanism.
   Respect the adapter contract: `soh_fn` is pure; history is updated only in
   `commit_fn`.
2. **Markets interface** (`markets/base.py`): a `Market` protocol with
   `products()`, `price_frame(start, end)`, and a dispatch-contribution hook
   (variables, constraints, revenue terms) so FCR-D capacity can later be
   co-optimized with day-ahead. Implement only `DayAheadMarket` by wrapping the
   existing logic. Golden tests must still pass. Write a short design note in
   `docs/markets.md` describing how FCR-D up/down (capacity €/MW/h, SOC
   headroom, activation from grid frequency) would plug in. Don't implement it.

**Done when:** a test registers a toy SOH model from a plugin file, and a
config run uses it as both evaluator and planner; golden tests unchanged.

### M6 — Docs and quickstart
- README: what it is, a 5-minute quickstart (`make setup && make demo && make ui`),
  how to get an ENTSO-E token, how to add a forecaster or SOH model, and the
  assumptions table (copy from the current README and keep it current).
- `docs/architecture.md`: one diagram (Mermaid) of data → config → runner →
  run dir → UI; the info-set rule; planner vs evaluator.
- `notebooks/quickstart.ipynb`: load a run from `runs/` and reproduce two UI charts.

## 4. Visual design rules (UI)
- Plotly template in `ui/theme.py`. Categorical colors in this fixed order,
  never cycled or regenerated; a series keeps its color when filters change:
  `#257de0, #f47230, #00b894, #f2a600, #ee7fac, #008a17, #6a4ce2, #ec4647`.
  Assign colors by strategy name (stable hash → slot), not by plot order.
- Ink `#191919`, secondary ink `#666666`, gridlines `#e7e7e7`, axis `#c2c2c2`, surface white.
  Respect Streamlit dark theme by switching to a dark template variant.
- Sequential scales use a single hue (blues). Diverging scales (e.g. net vs
  benchmark) use two hues with a gray midpoint.
- **One y-axis per chart.** Different units go in stacked subplots with a shared x.
- Lines 2 px; hover on everything; a legend whenever there are ≥2 series; no
  numbers printed on every point.
- Units in every axis title (EUR/MWh, MW, %, kEUR).

## 5. Rules for working in this repo
- Work milestone by milestone. Don't start the next milestone until the
  current one's checks pass and it's committed.
- **Stop and ask before** changing any of: the LP formulation or objective,
  settlement arithmetic, the information-set rule in the backtester, the
  idle-baseline degradation charging, or golden files.
- Never commit `.env`, `data/`, `runs/`, or API keys. Ask before pushing to a remote.
- New dependencies beyond §M0: allowed if small and justified in the commit message.
- Prefer small, reviewable commits with conventional-commit messages.
- When a test fails, fix the cause; don't loosen tolerances or delete tests
  without asking.
- At the end of each milestone, update the status checklist below.

## 6. Status
- [x] M0 scaffold
- [x] M1 golden + perf
- [ ] M2 config / runner / CLI / vintages / live ENTSO-E test (all done except the live run: needs ENTSOE_API_KEY)
- [x] M3 UI MVP (Market Explorer, Run, Compare, Dispatch)
- [ ] M4 Degradation + Sensitivity pages
- [ ] M5 SOH plug-in + markets interface
- [ ] M6 docs + quickstart
