"""Compare fixed and day-ahead-informed storage thresholds on matched RT intervals."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .paper_rt15_exogenous import day_ahead
from .rt15_storage_replay import Battery, SPLIT, simulate
from .rt_dispatch import QUARTER, TZ

DISPUTED_DA_DAY = "2026-11-01"


def bands(index, cleared, low, high):
    local = index.tz_convert(TZ)
    upcoming = pd.DataFrame(index=index)
    for offset in range(1, 5):
        delivery = index.floor("h")+pd.Timedelta(hours=offset)
        same_day = delivery.tz_convert(TZ).date == local.date
        upcoming[offset] = np.where(same_day, cleared.reindex(delivery).to_numpy(), np.nan)
    usable = upcoming.notna().sum(axis=1).ge(2)
    center = upcoming.median(axis=1)
    # Retain the calibrated width. Move the thresholds halfway from their
    # historical center toward already-cleared prices for the remaining day.
    move = (.5*(center-.5*(low+high))).where(usable, 0.)
    return low+move, high+move, usable, cleared.reindex(index.floor("h")).set_axis(index)


def run(source, da, output):
    cleared = day_ahead(da)
    results, ledgers = [], []
    for delay in (1, 5):
        raw = pd.read_parquet(source/f"lag{delay}_predictions.parquet")
        raw = raw.loc[raw.index.tz_convert(TZ).strftime("%Y-%m-%d") != DISPUTED_DA_DAY]
        if raw.index.has_duplicates or not raw.index.is_monotonic_increasing:
            raise ValueError("Forecasts must have sorted unique quarter-hour issues")
        calibration = raw.loc[raw.index+2*QUARTER <= SPLIT]
        test = raw.loc[raw.index >= SPLIT].copy()
        low, high = calibration.actual.quantile([.2, .8])
        mark = calibration.actual.median()
        buy, sell, active, da_anchor = bands(test.index, cleared, low, high)
        test["equal_blend"] = .5*(test.two_part_lstm+test.two_part_lightgbm)
        test["cleared_day_ahead"] = da_anchor
        models = ("older_settlement", "two_part_lightgbm", "two_part_lstm", "equal_blend", "cleared_day_ahead")
        if not np.isfinite(test[["actual", *models]].to_numpy()).all() or not low < high:
            raise ValueError("Missing matched inputs or invalid bounds")
        for cost in (0., 2., 5.):
            for name in models:
                for strategy, buy_limit, sell_limit in (("fixed", low, high), ("da_informed", buy, sell)):
                    trial = simulate(test, test[name], buy_limit, sell_limit, mark, cost, Battery())
                    trial = trial.assign(delay_minutes=delay, model=name, policy=strategy, cost_per_mwh=cost,
                                         da_band_available=active)
                    ledgers.append(trial)
                    cash = trial.energy_cash_usd.sum()
                    marked = trial.marked_inventory_usd.iloc[-1]
                    path = trial.cumulative_cash_usd+trial.marked_inventory_usd
                    results.append({"delay_minutes": delay, "model": name, "policy": strategy,
                                    "cost_per_mwh": cost, "quarters": len(trial),
                                    "da_band_quarters": int(active.sum()), "total_pnl_usd": cash+marked,
                                    "energy_cash_usd": cash, "terminal_inventory_usd": marked,
                                    "max_marked_drawdown_usd": (path.cummax().clip(lower=0)-path).max(),
                                    "throughput_mwh": (trial.charge_mwh+trial.discharge_mwh).sum()})
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output/"summary.csv", index=False)
    pd.concat(ledgers).to_parquet(output/"intervals.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "da", "output"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
