"""Separate ERCOT system prices, peer-hub prices and the North Hub spread."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .paper_rt15 import price_design
from .paper_rt15_exogenous import day_ahead
from .paper_rt15_historical_hubs import event_cohorts, make_panel
from .rt15_experiment import score
from .rt15_system_archive import PHYSICAL, PRICE
from .rt15_system_basis import CUTOFF, design, fit
from .rt_dispatch import QUARTER, TZ

PEERS = ["HB_HOUSTON", "HB_SOUTH", "HB_WEST"]


def peer_design(panel, hubs):
    peers = hubs[PEERS].dropna()
    median = peers.median(axis=1)
    older = median.reindex(panel.index-2*QUARTER).set_axis(panel.index)
    panel = panel.assign(
        target_peer_system=median-panel.target_system,
        target_north_peer=panel.actual-median,
        older_peer_system=older-panel.older_system_price,
        older_north_peer=panel.lag_2-older,
    )
    extra = ["older_north_peer", "older_peer_system"]
    for hub in PEERS:
        deviation = peers[hub]-median
        recent = deviation.reindex(panel.index-2*QUARTER).set_axis(panel.index)
        previous = deviation.reindex(panel.index-3*QUARTER).set_axis(panel.index)
        columns = {f"{hub.lower()}_deviation": recent, f"{hub.lower()}_deviation_change": recent-previous}
        panel = panel.assign(**columns)
        extra.extend(columns)
    return panel, extra


def event_quarters(test, events):
    rows = []
    for start, group in events.loc[events.event_start.ge(CUTOFF)].groupby("event_start"):
        finish = group.loc[group.phase.eq("first_sub_200"), "quarter"]
        if finish.empty:
            continue
        dates = pd.date_range(start, finish.iloc[0], freq=QUARTER)
        if dates.isin(test.index).all():
            rows.append(pd.DataFrame({"quarter": dates, "event_start": start}))
    if not rows:
        raise ValueError("No complete held-out spike events")
    return pd.concat(rows, ignore_index=True)


def paired(data, name, clock, phase):
    error = (data[name]-data.actual).abs() - (data.two_part-data.actual).abs()
    timestamps = data.event_start if "event_start" in data else data.index.to_series()
    days = timestamps.dt.tz_convert(TZ).dt.date
    blocks = error.groupby(days).agg(["sum", "size"])
    draws = np.random.default_rng(17).integers(0, len(blocks), size=(10_000, len(blocks)))
    boot = blocks["sum"].to_numpy()[draws].sum(axis=1) / blocks["size"].to_numpy()[draws].sum(axis=1)
    low, high = np.quantile(boot, [.025, .975])
    return {"minutes": clock, "cohort": phase, "model": name, "n": len(data),
            "mae_difference": error.mean(), "low_95": low, "high_95": high}


def run(hubs, system, dispatch, day_ahead_file, output):
    output.mkdir(parents=True, exist_ok=True)
    model_dir = output/"models"
    model_dir.mkdir(exist_ok=True)
    hubs = pd.read_parquet(hubs)
    system = pd.read_parquet(system).realized_system_component
    reports = pd.read_parquet(dispatch)
    north = hubs.HB_NORTH.rename("price").rename_axis("delivery_start_utc").reset_index()
    base = price_design(north, 2)
    base["day_ahead"] = day_ahead(day_ahead_file).reindex(base.index.floor("h")).to_numpy()
    base["day_ahead_gap"] = base.day_ahead-base.lag_2
    base, core, geo = make_panel(base, hubs)
    fields = core + geo + PRICE + PHYSICAL + ["last_system_price", "older_system_price", "older_north_basis"]
    events = event_cohorts(base.actual)
    targets = ["actual", "target_system", "target_basis", "target_peer_system", "target_north_peer"]
    scores, audit, coverage, attribution = [], [], [], []
    for delay in (1, 5):
        panel, extra = peer_design(design(base, reports, system, delay), hubs)
        available = panel.dropna(subset=fields+extra+targets)
        train = available.loc[available.index+2*QUARTER <= CUTOFF]
        test = available.loc[available.index >= CUTOFF]
        if not np.allclose(available[["target_system", "target_peer_system", "target_north_peer"]].sum(axis=1), available.actual):
            raise ValueError("Three-part target does not match North Hub price")

        def predict(name, columns, target, anchor):
            return fit(train, test, columns, target, anchor, model_dir/f"lag{delay}_{name}.joblib.gz")

        system_price = predict("system", fields, "target_system", "last_system_price")
        north_basis = predict("north_basis", fields, "target_basis", "older_north_basis")
        enhanced = fields+extra
        enhanced_basis = predict("north_basis_with_individual_peers", enhanced, "target_basis", "older_north_basis")
        peer_system = predict("peer_system", enhanced, "target_peer_system", "older_peer_system")
        north_peer = predict("north_peer", enhanced, "target_north_peer", "older_north_peer")
        pred = test[targets].assign(system_forecast=system_price, peer_system_forecast=peer_system,
                                    north_peer_forecast=north_peer, north_basis_forecast=north_basis)
        names = ["two_part", "two_part_individual_peers", "three_part"]
        pred = pred.assign(two_part=system_price+north_basis, two_part_individual_peers=system_price+enhanced_basis,
                           three_part=system_price+peer_system+north_peer)
        whole = event_quarters(pred, events).merge(
            pred.reset_index(names="quarter"), on="quarter", validate="many_to_one",
        )
        phases = events.loc[events.event_start.isin(whole.event_start)].merge(whole, on=["event_start", "quarter"])
        hours = pred.index.tz_convert(TZ).hour
        cohorts = {"all": pred, "evening": pred.loc[(hours >= 19) & (hours < 22)],
                   "above_200": pred.loc[pred.actual.gt(200)], "whole_events": whole} | dict(list(phases.groupby("phase")))
        for phase, points in cohorts.items():
            for name in names:
                scores.append({"minutes": delay, "cohort": phase, "model": name,
                               **score(points.actual.to_numpy(), points[name].to_numpy())})
                if name != "two_part":
                    audit.append(paired(points, name, delay, phase))
        diagnostics = pred.assign(
            system_error=pred.system_forecast-pred.target_system,
            north_basis_error=pred.north_basis_forecast-pred.target_basis,
            peer_error=pred.peer_system_forecast-pred.target_peer_system,
            north_peer_error=pred.north_peer_forecast-pred.target_north_peer,
            absolute_error=(pred.two_part-pred.actual).abs(),
        )
        largest = diagnostics.nlargest(30, "absolute_error")
        largest.to_csv(output/f"lag{delay}_largest_misses.csv")
        reversals = phases.loc[phases.phase.eq("first_sub_200"), "quarter"]
        for name, rows in (("largest_30_misses", largest), ("first_sub_200", diagnostics.loc[reversals])):
            system_abs, basis_abs = rows.system_error.abs(), rows.north_basis_error.abs()
            attribution.append({"minutes": delay, "cohort": name, "n": len(rows),
                                "system_larger_error_n": int(system_abs.gt(basis_abs).sum()),
                                "system_mae": system_abs.mean(), "north_basis_mae": basis_abs.mean()})
        pred.to_parquet(output/f"lag{delay}_predictions.parquet")
        phases.to_csv(output/f"lag{delay}_phases.csv", index=False)
        whole.to_csv(output/f"lag{delay}_whole_events.csv", index=False)
        coverage.append({"minutes": delay, "train_n": len(train), "test_n": len(pred),
                         "last_training_delivery": train.index.max(), "first_test_delivery": pred.index.min(),
                         "last_test_delivery": pred.index.max(), "complete_events": whole.event_start.nunique()})
    pd.DataFrame(scores).to_csv(output/"metrics.csv", index=False)
    pd.DataFrame(audit).to_csv(output/"paired.csv", index=False)
    pd.DataFrame(coverage).to_csv(output/"coverage.csv", index=False)
    pd.DataFrame(attribution).to_csv(output/"component_error_summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("hubs", "system", "dispatch", "day-ahead", "output"):
        parser.add_argument("--"+flag, type=Path, required=True)
    args = parser.parse_args()
    run(args.hubs, args.system, args.dispatch, args.day_ahead, args.output)
