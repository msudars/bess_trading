# CLAUDE.md

Degradation-aware BESS trading research platform: simulate a battery trading in
European power markets on public prices, scored net of battery ageing. The build
plan is in `PLAN.md`; follow its milestones in order.

## Commands
```bash
uv sync --all-extras          # install
uv run pytest -m "not live"   # tests (live = hits ENTSO-E, needs ENTSOE_API_KEY)
uv run ruff check . && uv run ruff format .
uv run bess run configs/demo_synthetic.yaml
uv run bess ui                # streamlit app
```

## Conventions
- **Time:** every series uses a tz-aware **UTC** index on a regular 15-min grid.
  Delivery days are CET/CEST calendar days (`timeutils.MARKET_TZ`). Never assume
  96 quarters per day: DST days have 92 or 100. Group by `market_dates(index)`.
- **pandas ≥ 3:** datetime units may be `us`/`s`. Never do arithmetic on `.asi8`.
  Use `(t1 - t0) / pd.Timedelta(hours=1)` (see `timeutils.period_hours`). This
  bug has already bitten once.
- **Units in names:** `_eur`, `_eur_mwh`, `_mw`, `_mwh`, `_frac`, `_min`.
  Power is grid-side MW; `net_mw = p_discharge_mw - p_charge_mw` (+ = selling).
- **SOC:** `soc_mwh` is end-of-period stored energy; `soc_frac` is relative to
  *current usable* energy (nameplate × SOH).
- Before 2025-10-01 the SDAC day-ahead product was hourly: prices repeat over 4
  quarters, and power must be constant within the hour (`native_res_min == 60`).

## Invariants (tests guard these; ask before changing)
1. **Information set:** for delivery day D, the forecaster receives prices with
   delivery date ≤ D-1 only. `test_no_lookahead` must keep passing. Any new
   forecaster or feature pipeline must respect this (and later, archived forecast vintages).
2. **Planner vs evaluator:** the optimizer plans with `planning_cost_eur_per_mwh`
   (linear, keeps it an LP). Realized ageing comes from the evaluator's
   `soh_after`. Every strategy in a run uses the same evaluator.
3. **Idle baseline:** strategies are charged only for ageing beyond an idle day
   from the same state (calendar ageing excluded); `deg_value_total_eur` logs everything.
4. **SOH adapter contract:** `soh_fn(state, params, day)` is pure (it's also
   called on hypothetical idle/probe days). Model history updates happen only in
   `commit_fn`, once per real day.
5. **Golden results** (`tests/golden/`) change only via `--update-golden`, with
   the reason stated in the commit.

## Known limitations (don't "fix" silently; they're roadmap items)
- Price-taker; a fixed price-independent schedule instead of a bid curve; DA only; perfect execution.
- Full-window perfect foresight is solved at initial SOH (ignores fade). Use
  the rolling oracle as the benchmark for long, high-fade windows.
- Planning cost is per MWh discharged only. SOC-dwell and C-rate effects
  aren't priced yet (Phase 3).
- The ENTSO-E loader hasn't yet been validated against the live API (PLAN M2.6).

## Layout
Core logic in `src/bess_trading/core/` (after M0). Data loaders in `data/`.
Configs/runs in `experiments/`. UI in `ui/`. The UI reads results only through
`experiments/store.py`, and launches runs as subprocesses.
