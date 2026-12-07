#!/usr/bin/env python
"""Phase 1-2 backtest: perfect-foresight bound vs forecast-driven rolling dispatch.

Examples
--------
# real data (needs ENTSOE_API_KEY in the environment)
python scripts/run_backtest.py --zone DK_1 --start 2024-01-01 --end 2025-12-31

# compare a hydro zone
python scripts/run_backtest.py --zone NO_1 --start 2024-01-01 --end 2025-12-31

# pipeline check without a token
python scripts/run_backtest.py --synthetic DK1 --start 2025-01-01 --end 2025-12-31
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from bess_trading import (
    BacktestConfig,
    BatteryParams,
    LagBlendForecaster,
    LinearThroughputDegradation,
    NoDegradation,
    PerfectForesight,
    compare,
    run_perfect_foresight,
    run_rolling_backtest,
)
from bess_trading.core import plots
from bess_trading.core.degradation import EmpiricalFadeDegradation
from bess_trading.core.metrics import regret_decomposition
from bess_trading.data import fetch_day_ahead_prices, synthetic_day_ahead_prices


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zone", default="DK_1", help="ENTSO-E zone code, e.g. NO_1, SE_4, DK_1, DE_LU")
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--synthetic", choices=["DK1", "NO1"], help="use synthetic prices instead of ENTSO-E")
    ap.add_argument("--power", type=float, default=1.0, help="MW")
    ap.add_argument("--energy", type=float, default=2.0, help="MWh nameplate")
    ap.add_argument("--rte", type=float, default=0.90, help="round-trip efficiency")
    ap.add_argument("--fee-charge", type=float, default=0.0, help="EUR/MWh grid fee on charging")
    ap.add_argument("--cycle-life", type=float, default=6000.0, help="full cycles to EOL (linear model)")
    ap.add_argument("--horizon", type=int, default=2, help="planning horizon in days (commit day 1)")
    ap.add_argument(
        "--evaluator",
        choices=["none", "linear", "empirical"],
        default="empirical",
        help="ground-truth ageing model used to score all strategies",
    )
    ap.add_argument(
        "--no-simultaneous", action="store_true", help="forbid simultaneous charge/discharge (MILP)"
    )
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()

    out = Path(args.outdir) / (f"synthetic_{args.synthetic}" if args.synthetic else args.zone)
    out.mkdir(parents=True, exist_ok=True)

    # warm-up: load a week before start so the forecaster has history on day 1
    pre = (pd.Timestamp(args.start) - pd.Timedelta(days=8)).strftime("%Y-%m-%d")
    if args.synthetic:
        prices = synthetic_day_ahead_prices(pre, args.end, style=args.synthetic)
    else:
        prices = fetch_day_ahead_prices(args.zone, pre, args.end)
    prices.to_csv(out / "prices_15min.csv")
    print(f"prices: {len(prices):,} quarter-hours, {prices.index[0]} .. {prices.index[-1]}")

    eta = args.rte**0.5
    p = BatteryParams(
        power_mw=args.power,
        energy_mwh=args.energy,
        eta_charge=eta,
        eta_discharge=eta,
        grid_fee_charge_eur_mwh=args.fee_charge,
    )
    cfg = BacktestConfig(
        horizon_days=args.horizon, start=args.start, end=args.end, prevent_simultaneous=args.no_simultaneous
    )
    evaluator = {
        "none": NoDegradation(),
        "linear": LinearThroughputDegradation(args.cycle_life),
        "empirical": EmpiricalFadeDegradation(full_dod_cycles_to_eol=args.cycle_life),
    }[args.evaluator]
    linear = LinearThroughputDegradation(args.cycle_life)

    persistence = LagBlendForecaster({1: 1.0}, name="persistence")
    blend = LagBlendForecaster({1: 0.5, 7: 0.5}, name="lag1+7")

    runs = [
        (
            "PF full window, no deg cost",
            lambda: run_perfect_foresight(
                prices, p, NoDegradation(), evaluator, cfg, name="PF full | plan none"
            ),
        ),
        (
            "rolling oracle, no deg cost",
            lambda: run_rolling_backtest(
                prices, p, PerfectForesight(), NoDegradation(), evaluator, cfg, name="oracle | plan none"
            ),
        ),
        (
            "rolling persistence, no deg cost",
            lambda: run_rolling_backtest(
                prices, p, persistence, NoDegradation(), evaluator, cfg, name="persistence | plan none"
            ),
        ),
        (
            "rolling lag1+7, no deg cost",
            lambda: run_rolling_backtest(
                prices, p, blend, NoDegradation(), evaluator, cfg, name="lag1+7 | plan none"
            ),
        ),
        (
            "rolling oracle, linear deg cost",
            lambda: run_rolling_backtest(
                prices, p, PerfectForesight(), linear, evaluator, cfg, name="oracle | plan linear"
            ),
        ),
        (
            "rolling lag1+7, linear deg cost",
            lambda: run_rolling_backtest(
                prices, p, blend, linear, evaluator, cfg, name="lag1+7 | plan linear"
            ),
        ),
    ]
    results = []
    for label, fn in runs:
        t = time.time()
        results.append(fn())
        print(f"  {label:<36s} {time.time() - t:6.1f}s")

    tab = compare(results)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    cols = [
        "revenue_eur",
        "deg_value_eur",
        "net_eur",
        "net_eur_per_mw_year",
        "efc_per_day",
        "revenue_per_mwh_discharged",
        "soh_end",
        "forecast_mae",
        "capture_%",
    ]
    print("\n", tab[cols].round(2).to_string())
    tab.to_csv(out / "summary.csv")

    dec = regret_decomposition(results[0], results[1], results[3])
    print("\nRegret decomposition (market side, before ageing), lag1+7 vs bound:\n", dec.round(1).to_string())
    dec.to_csv(out / "regret_decomposition.csv")

    for r in results:
        safe = r.name.replace(" | ", "__").replace(" ", "_")
        r.daily.to_csv(out / f"daily__{safe}.csv")

    plots.cumulative_net(
        results,
        out / "cumulative_net.png",
        title=f"Cumulative net revenue - {args.synthetic or args.zone}, {p.power_mw:g} MW / {p.energy_mwh:g} MWh",
    )
    plots.soh_paths(results, out / "soh_paths.png")
    mid = results[3].daily.index[len(results[3].daily) // 2]
    plots.dispatch_week(results[3], out / "dispatch_week_forecast.png", start=str(mid))
    plots.dispatch_week(results[5], out / "dispatch_week_forecast_linear_cost.png", start=str(mid))
    print(f"\nwrote results to {out}/")


if __name__ == "__main__":
    main()
