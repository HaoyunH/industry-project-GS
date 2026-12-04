"""Replay a hypothetical storage dispatch policy at North Hub settlement marks."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .rt_dispatch import QUARTER, TZ

SPLIT = pd.Timestamp("2026-08-01", tz=TZ)
INTERVAL_HOURS = .25


@dataclass(frozen=True)
class Battery:
    power_mw: float = 1.
    capacity_mwh: float = 2.
    round_trip_efficiency: float = .9


def simulate(frame, forecast, low, high, mark, cost, battery):
    eta = battery.round_trip_efficiency**.5
    interval_mwh = battery.power_mw*INTERVAL_HOURS
    energy = 0.
    rows = []
    low = np.broadcast_to(low, len(frame))
    high = np.broadcast_to(high, len(frame))
    for issue, quote, settled, buy_limit, sell_limit in zip(frame.index, forecast, frame.actual, low, high):
        beginning = energy
        # Thresholds represent marginal inventory value at the grid meter.
        buy = min(interval_mwh, (battery.capacity_mwh-energy)/eta) if quote+cost <= buy_limit else 0.
        sell = min(interval_mwh, energy*eta) if quote-cost >= sell_limit else 0.
        energy += buy*eta-sell/eta
        cash = (sell-buy)*settled-cost*(buy+sell)
        rows.append({"issue_at_utc": issue, "forecast": quote, "settlement": settled,
                     "charge_mwh": buy, "discharge_mwh": sell, "starting_soc_mwh": beginning,
                     "ending_soc_mwh": energy, "energy_cash_usd": cash,
                     "buy_limit_usd_per_mwh": buy_limit, "sell_limit_usd_per_mwh": sell_limit})
    result = pd.DataFrame(rows).set_index("issue_at_utc")
    if (result.ending_soc_mwh.lt(-1e-9).any() or result.ending_soc_mwh.gt(battery.capacity_mwh+1e-9).any()
            or (result.charge_mwh.gt(0) & result.discharge_mwh.gt(0)).any()):
        raise ValueError("Storage energy balance or dispatch constraints failed")
    result["cumulative_cash_usd"] = result.energy_cash_usd.cumsum()
    result["marked_inventory_usd"] = result.ending_soc_mwh*eta*mark
    return result


def run(source, output):
    reports, intervals = [], []
    battery = Battery()
    for assumed_delay in (1, 5):
        raw = pd.read_parquet(source / f"lag{assumed_delay}_predictions.parquet")
        if raw.index.has_duplicates or not raw.index.is_monotonic_increasing:
            raise ValueError("Require ordered unique quarter-hour rows")
        calibration = raw.loc[raw.index+2*QUARTER <= SPLIT]
        low, high = calibration.actual.quantile([.2, .8])
        mark = calibration.actual.median()
        if not low < high:
            raise ValueError("Calibration must have distinct buy and sell thresholds")
        test = raw.loc[raw.index >= SPLIT].copy()
        test["equal_blend"] = .5*(test.two_part_lightgbm+test.two_part_lstm)
        model_names = ("older_settlement", "two_part_lightgbm", "two_part_lstm", "equal_blend")
        if not np.isfinite(test[["actual", *model_names]]).all().all():
            raise ValueError("All strategies need the same finite forecasts and settlements")
        for cost in (0., 2., 5.):
            for model in model_names:
                chosen = simulate(test, test[model], low, high, mark, cost, battery)
                intervals.append(chosen.assign(model=model, dispatch_delay_minutes=assumed_delay,
                                               cost_per_mwh=cost))
                cash = chosen.energy_cash_usd.sum()
                marked = chosen.marked_inventory_usd.iloc[-1]
                path = chosen.cumulative_cash_usd + chosen.marked_inventory_usd
                drawdown = (path.cummax().clip(lower=0)-path).max()
                reports.append({"model": model, "dispatch_delay_minutes": assumed_delay,
                                "cost_per_mwh": cost, "quarters": len(chosen), "train_quarters": len(calibration),
                                "buy_threshold": low, "sell_threshold": high, "median_inventory_mark": mark,
                                "charge_mwh": chosen.charge_mwh.sum(), "discharge_mwh": chosen.discharge_mwh.sum(),
                                "ending_soc_mwh": chosen.ending_soc_mwh.iloc[-1],
                                "energy_cash_usd": cash, "terminal_inventory_usd": marked,
                                "total_pnl_usd": cash+marked, "max_marked_drawdown_usd": drawdown})
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(reports).to_csv(output/"summary.csv", index=False)
    pd.concat(intervals).to_parquet(output/"intervals.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
