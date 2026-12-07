# bess-trading: degradation-aware BESS dispatch backtester

Phase 1–2 skeleton for simulating a battery trading in the day-ahead market on
public prices, with a slot for an SOH forecaster.

* **Data:** ENTSO-E Transparency Platform loader (all Nordic zones + DE_LU),
  normalized to a 15-min UTC grid that spans the SDAC switch from 60-min to 15-min
  MTU on 2025-10-01. Monthly parquet cache. Also a CSV loader and a synthetic generator.
* **Optimizer:** LP for arbitrage (HiGHS via cvxpy); optional MILP to forbid
  simultaneous charge/discharge at negative prices; hourly-block constraints for
  pre-Oct-2025 periods.
* **Backtester:** rolling horizon (plan D..D+h-1, commit D) with a strict
  information set: the forecaster only receives prices up to D-1. A test checks
  this by perturbing future prices.
* **Benchmarks:** full-window perfect foresight (upper bound) and rolling oracle,
  with a regret decomposition into *horizon loss* and *forecast loss*.
* **Degradation:** **planning** model (the linear €/MWh cost the optimizer sees) is
  separate from the **evaluation** model (ground-truth ageing that updates SOH and
  shrinks usable capacity day by day). Every strategy is scored with the same
  evaluator. Strategies are charged only for ageing beyond an idle day, since
  calendar ageing happens anyway.

```
src/bess_trading/
 data/             ENTSO-E / CSV / synthetic prices -> 15-min grid
 core/
   battery.py       BatteryParams, BatteryState (SOH-dependent SOC window)
   optimizer.py     dispatch LP / MILP
   forecast.py      forecaster interface + lag-blend baselines (persistence, weekly)
   degradation.py   DegradationModel interface, linear, empirical (rainflow), SOH-model adapter
   backtest.py      run_perfect_foresight, run_rolling_backtest
   metrics.py       summary, comparison, regret decomposition
   plots.py         cumulative net revenue, SOH paths, dispatch week
scripts/run_backtest.py         CLI for the standard comparison
examples/plug_in_soh_model.py   template for plugging in your SOH model
tests/test_core.py              physics, no-lookahead, bound ordering, DST, rainflow, adapter
```

## Setup

```bash
uv sync --all-extras
uv run pytest -m "not live"
```

**ENTSO-E token:** register at transparency.entsoe.eu, then request Restful API
access. ENTSO-E's current instructions are on their site; historically this
meant emailing their support desk. Then:

```bash
export ENTSOE_API_KEY=...
uv run python scripts/run_backtest.py --zone DK_1 --start 2024-01-01 --end 2025-12-31
uv run python scripts/run_backtest.py --zone NO_1 --start 2024-01-01 --end 2025-12-31   # hydro contrast
uv run python scripts/run_backtest.py --synthetic DK1 --start 2025-01-01 --end 2025-12-31  # no token
```

A year of 15-min data runs six strategies in about 40 s on a laptop-class CPU.
Outputs go to `results/<zone>/`: `summary.csv`, `regret_decomposition.csv`, daily
logs per strategy, and plots.

## Plugging in your SOH model

Wrap it with `SOHForecasterDegradation`:

```python
truth = SOHForecasterDegradation(
    soh_fn=model.soh_fn,  # (state, params, day_df) -> SOH after the day.  PURE.
    commit_fn=model.commit,  # (state, params, day_df, soh_new) -> None. Real days only.
    plan_with_probe=True,  # derive a linear EUR/MWh planning cost from the model
)
run_rolling_backtest(
    prices,
    params,
    forecaster,
    planner_degradation=truth,  # or LinearThroughputDegradation(), NoDegradation()
    evaluator_degradation=truth,
)
```

`day_df` has a UTC 15-min index and columns `price_eur_mwh, p_charge_mw,
p_discharge_mw, net_mw, soc_mwh, soc_frac`. `state` carries `soc_mwh, soh,
cum_discharge_mwh, cum_efc, age_days`.

`soh_fn` is called on hypothetical days too (an idle baseline every day, and
probe days for the planning cost), so it must not mutate anything. Keep usage
history in your object and append to it only in `commit_fn`. See
`examples/plug_in_soh_model.py`.

The probe computes the extra SOH loss of one full cycle vs an idle day and turns
it into EUR per MWh discharged, valued at
`replacement_cost × nameplate / (1 − EOL_SOH)` per unit SOH. It's re-estimated
every `probe_every_days`, so the planning cost follows the model's view as the
battery ages.

## Assumptions (all of these overstate revenue)

| Assumption | Reality | Phase to relax |
|---|---|---|
| Price-taker | A large BESS moves prices in thin zones | sensitivity / bid-curve model |
| Price-independent schedule | Real DA bids are price–quantity curves | bid-curve construction from forecast quantiles |
| DA only | Intraday rebalancing, imbalance settlement | 4 |
| Perfect execution | Availability, ramping, aux load, SOC estimation error | 4 (value of SOC/SOH accuracy) |
| No grid tariffs by default | Norwegian energy-link + capacity tariffs matter | set `--fee-charge`, add capacity term |
| Past prices ≈ future prices | Battery build-out compresses spreads and reserve prices | scenario overlays |
| Linear planning cost per MWh discharged | Ageing depends on SOC dwell, DoD, C-rate, temperature | 3 |

The full-window perfect-foresight run is solved at initial SOH with a constant
cost, so over long windows with heavy fade use the rolling oracle as the benchmark.

## Results on synthetic data (pipeline check only)

Synthetic "DK1-like" 2025, 1 MW / 2 MWh, RTE 90 %, empirical-fade evaluator:

| strategy | net kEUR | EFC/day | capture vs PF |
|---|---|---|---|
| PF full, no deg cost | 43.3 | 2.36 | 100 % |
| rolling oracle | 42.6 | 2.34 | 98.5 % |
| persistence | 33.8 | 2.24 | 78.1 % |
| lag1+7 blend | 35.7 | 2.08 | 82.6 % |
| oracle, linear 41.7 €/MWh cost | 28.5 | 0.64 | 65.8 % |
| lag1+7, linear cost | 23.5 | 0.65 | 54.3 % |

These numbers say nothing about real markets. They do show that the machinery
reacts the right way:
* Horizon loss from a 2-day horizon is small (~1 %), and forecast error accounts
  for most of the gap.
* With a "truth" model where shallow cycles do relatively little damage
  (DoD^1.5), a flat throughput cost **over-penalizes**, and the planner leaves
  money on the table. The reverse happens when the truth is harsher than the
  planner assumes. Measuring that mismatch with a real SOH model is the core of Phase 3.

## Roadmap

3. **Degradation-aware planning.** Sweep planner models against a fixed evaluator
   (your SOH model): none / linear / rainflow / probe. Add SOC-dwell cost terms
   (piecewise-linear in SOC, still an LP) and C-rate limits that change with SOH.
   Metric: lifetime NPV, not annual revenue.
4. **Market stacking.** FCR-D up/down capacity co-optimized with DA. Use
   Fingrid / SVK / Statnett reserve prices, plus grid-frequency data to simulate
   activation energy and SOC drift. Add availability penalties.
5. **Research layer.** Decision-focused learning for the price forecaster, and
   conformal prediction intervals for risk-aware (CVaR) bidding and for the value
   of SOH estimation accuracy in EUR.
