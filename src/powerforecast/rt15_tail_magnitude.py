"""Test target-magnitude weighting for the two-part North Hub point forecast."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .paper_rt15 import price_design
from .paper_rt15_exogenous import day_ahead
from .paper_rt15_historical_hubs import event_cohorts, make_panel, threshold_at_budget
from .rt15_experiment import score
from .rt15_system_archive import PHYSICAL, PRICE
from .rt15_system_basis import CUTOFF, design, fit
from .rt_dispatch import QUARTER, TZ


def forecasts(train, test, fields, root):
    def component(model, target, anchor, weight=None):
        return fit(train, test, fields, target, anchor, root / f"{model}_{target}.joblib.gz",
                   sample_weight=weight)

    system = component("unweighted", "target_system", "last_system_price")
    basis = component("unweighted", "target_basis", "older_north_basis")
    system_shift = (train.target_system - train.last_system_price).abs()
    basis_shift = (train.target_basis - train.older_north_basis).abs()
    fast_system = component("move_weighted", "target_system", "last_system_price",
                            1 + (system_shift / 100).clip(upper=4))
    fast_basis = component("move_weighted", "target_basis", "older_north_basis",
                           1 + (basis_shift / 100).clip(upper=4))
    spike_weight = 1 + 3 * train.actual.gt(200)
    high_system = component("spike_weighted", "target_system", "last_system_price", spike_weight)
    high_basis = component("spike_weighted", "target_basis", "older_north_basis", spike_weight)

    active = ((test.last_system_price.ge(150) | test.lag_2.ge(150))
              | test.system_lambda_change.abs().ge(50))
    control = system + basis
    weighted = fast_system + fast_basis
    high = high_system + high_basis
    directional = high.where(test.system_lambda_change.ge(0), weighted)
    return {
        "two_part_base": control,
        "move_weighted_system": fast_system + basis,
        "move_weighted_basis": system + fast_basis,
        "move_weighted_both": weighted,
        "move_weighted_when_active": weighted.where(active, control),
        "spike_weighted_both": high,
        "spike_weighted_when_active": high.where(active, control),
        "directional_weighting_when_active": directional.where(active, control),
    }, active


def assess(data, events, names, delay):
    cohorts = events.merge(data.reset_index(names="quarter"), on="quarter", validate="many_to_one")
    windows = {"all": data, "outside_gate": data.loc[~data.gate], "in_gate": data.loc[data.gate],
               "above_200": data.loc[data.actual.gt(200)]}
    windows.update({phase: rows for phase, rows in cohorts.groupby("phase")})
    rows, comparisons = [], []
    for phase, selected in windows.items():
        for name in names:
            rows.append({"lag_assumption_minutes": delay, "phase": phase, "model": name,
                         **score(selected.actual.to_numpy(), selected[name].to_numpy())})
        for name in ("move_weighted_when_active", "spike_weighted_when_active",
                     "directional_weighting_when_active"):
            difference = (selected[name]-selected.actual).abs() - (selected.two_part_base-selected.actual).abs()
            day = (selected.event_start if "event_start" in selected else selected.index.to_series())
            key = day.dt.tz_convert(TZ).dt.date
            blocks = difference.groupby(key).agg(["sum", "size"])
            picks = np.random.default_rng(17).integers(0, len(blocks), size=(10000, len(blocks)))
            means = blocks["sum"].to_numpy()[picks].sum(axis=1) / blocks["size"].to_numpy()[picks].sum(axis=1)
            low, high = np.quantile(means, [.025, .975])
            comparisons.append({"lag_assumption_minutes": delay, "phase": phase, "model": name,
                                "n": len(selected), "mean_absolute_error_change": difference.mean(),
                                "interval_95_low": low, "interval_95_high": high})
    return rows, comparisons, cohorts


def run(hub_prices, system_prices, sced, da, output):
    output.mkdir(parents=True, exist_ok=True)
    hub = pd.read_parquet(hub_prices)
    series = hub.HB_NORTH.rename("price").rename_axis("delivery_start_utc").reset_index()
    base = price_design(series, 2)
    base["day_ahead"] = day_ahead(da).reindex(base.index.floor("h")).to_numpy()
    base["day_ahead_gap"] = base.day_ahead-base.lag_2
    base, core, geo = make_panel(base, hub)
    systems = pd.read_parquet(system_prices).realized_system_component
    reports = pd.read_parquet(sced)
    episodes = event_cohorts(base.actual)
    episodes = episodes.loc[episodes.event_start.ge(CUTOFF)]
    fields = core + geo + PRICE + PHYSICAL + ["last_system_price", "older_system_price", "older_north_basis"]
    metrics, deltas, alarm_ranks = [], [], []
    for lag in (1, 5):
        x = design(base, reports, systems, lag).dropna(subset=fields+["target_system", "target_basis"])
        train = x.loc[x.index+2*QUARTER <= CUTOFF]
        test = x.loc[x.index >= CUTOFF].copy()
        models = output / f"lag{lag}_models"
        models.mkdir(exist_ok=True)
        preds, gate = forecasts(train, test, fields, models)
        result = test[["actual", "system_run", "last_system_price", "lag_2", "system_lambda_change"]].assign(
            gate=gate, **preds)
        scores, comparisons, cases = assess(result, episodes, preds, lag)
        metrics.extend(scores)
        deltas.extend(comparisons)
        high = result.actual.gt(200)
        for budget in (12, 18):
            for name in preds:
                # Uses test-label frequency to compare the ranking only.
                cutoff = threshold_at_budget(result[name], high, budget)
                alerts = result[name].ge(cutoff)
                alarm_ranks.append({"assumed_delay_minutes": lag, "false_alarm_budget": budget,
                                    "model": name, "spikes_caught": int((alerts & high).sum()),
                                    "false_alarms": int((alerts & ~high).sum())})
        result.to_parquet(output / f"lag{lag}_predictions.parquet")
        cases.to_csv(output / f"lag{lag}_event_predictions.csv", index=False)
        print(lag, len(train), len(test), cases.event_start.nunique(), flush=True)
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(deltas).to_csv(output / "paired_mae.csv", index=False)
    pd.DataFrame(alarm_ranks).to_csv(output / "matched_alarm_ranks.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hub-prices", "system-prices", "sced", "da", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.hub_prices, args.system_prices, args.sced, args.da, args.output)
