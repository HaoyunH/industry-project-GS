"""Compare recent distinct dispatch runs with fixed five-minute snapshots."""
import argparse
from bisect import insort
from pathlib import Path

import numpy as np
import pandas as pd

from .paper_rt15_historical_hubs import event_cohorts
from .paper_rt15_reserve_tail import complete_events
from .rt15_dispatch_reference import FEATURES, inputs, original_sced
from .rt15_experiment import score
from .rt15_geography import settlement_ledger
from .rt15_system_basis import CUTOFF, fit
from .rt_dispatch import QUARTER, TZ

PRICE_PATH = ["age_minutes", "run_gap_minutes", "energy_slope", "energy_acceleration",
              "system_high_change", "adder_slope"]
CAPACITY_PATH = ["dispatch_band", "dispatch_band_change", "recent_upper_slope", "recent_lower_slope"]


def recent_runs(issues, reports, delay):
    """Retain the three newest execution times among releases already received."""
    runs = reports.sort_values("run", ignore_index=True)
    if runs.run.duplicated().any():
        raise ValueError("Ambiguous original SCED run")
    ready = runs.run + pd.Timedelta(minutes=delay)
    usable = ready.where(ready >= runs.published, runs.published)
    arrival = np.argsort(usable.array.asi8, kind="stable")
    visible = []
    next_release = 0
    selected = np.full((len(issues), 3), -1, dtype=int)
    for row, cutoff in enumerate(issues):
        while next_release < len(arrival) and usable.iloc[arrival[next_release]] <= cutoff:
            insort(visible, int(arrival[next_release]))
            visible = visible[-3:]
            next_release += 1
        selected[row, :len(visible)] = visible[::-1]
    snapshots = []
    for k in range(selected.shape[1]):
        indexes = selected[:, k]
        values = runs.iloc[np.maximum(indexes, 0)].set_axis(issues)
        snapshots.append(values.where((indexes >= 0) & (issues - values.run <= pd.Timedelta(minutes=25))))
    return snapshots


def add_path(frame, reports, delay):
    now, last, earlier = recent_runs(frame.index, reports, delay)
    if not now.run.equals(frame.sced0_run.astype(now.run.dtype)):
        raise ValueError("Most recent distinct execution must match the dispatch anchor")
    current_gap = (now.run-last.run).dt.total_seconds() / 60
    previous_gap = (last.run-earlier.run).dt.total_seconds() / 60
    recent = (now.system_lambda + now.energy_adder)
    prior = (last.system_lambda + last.energy_adder)
    old = (earlier.system_lambda + earlier.energy_adder)
    slope = (recent-prior) / current_gap
    features = pd.DataFrame({
        "age_minutes": (frame.index-now.run).dt.total_seconds() / 60,
        "run_gap_minutes": current_gap,
        "energy_slope": slope,
        "energy_acceleration": slope-(prior-old)/previous_gap,
        "system_high_change": recent - pd.concat([recent, prior, old], axis=1).max(axis=1, skipna=False),
        "adder_slope": (now.energy_adder-last.energy_adder)/current_gap,
        "dispatch_band": now.supply_limit_mw-now.down_limit_mw,
        "dispatch_band_change": (now.supply_limit_mw-now.down_limit_mw)-(earlier.supply_limit_mw-earlier.down_limit_mw),
        "recent_upper_slope": (now.supply_limit_mw-last.supply_limit_mw)/current_gap,
        "recent_lower_slope": (now.down_limit_mw-last.down_limit_mw)/current_gap,
    }, index=frame.index)
    for k, view in enumerate((now, last, earlier)):
        features[f"path_{k}_run"] = view.run
        features[f"path_{k}_published"] = view.published
        if "doc" in view:
            features[f"path_{k}_document"] = view.doc
            features[f"path_{k}_sha256"] = view.sha
    return frame.join(features)


def compare(frame, events, models, delay, sample, folder):
    complete = complete_events(events, frame.index)
    phases = complete.merge(frame.reset_index(names="quarter"), on="quarter", validate="many_to_one")
    cases = {"all": frame, "above_200": frame.loc[frame.actual.gt(200)],
             "quiet_after_nov11": frame.loc[frame.index >= pd.Timestamp("2026-11-12", tz=TZ)],
             **dict(list(phases.groupby("phase")))}
    phases.to_csv(folder / f"{sample}_events.csv", index=False)
    frame.to_parquet(folder / f"{sample}_predictions.parquet")
    return [{"delay_minutes": delay, "sample": sample, "phase": phase, "model": name,
             "complete_episodes": complete.event_start.nunique(),
             **score(subset.actual.to_numpy(), subset[name].to_numpy())}
            for phase, subset in cases.items() if len(subset) for name in models]


def run(hubs, system, releases, settlements, market, output):
    output.mkdir(parents=True, exist_ok=True)
    archive = pd.read_parquet(hubs)
    historical_sced = pd.read_parquet(system).assign(published=lambda frame: frame.run)
    assumed_settlements = archive.assign(settlement_posted=archive.index+2*QUARTER)
    original = original_sced(releases)
    known = (pd.concat([settlement_ledger(folder) for folder in settlements]).sort_values("settlement_posted")
             .drop_duplicates("issue_at_utc").set_index("issue_at_utc").sort_index())
    ledger = pd.read_parquet(market).set_index("issue_at_utc").sort_index()
    events = event_cohorts(archive.HB_NORTH)
    events = events.loc[events.event_start.ge(CUTOFF)]
    rows = []
    for delay in (1, 5):
        historical = add_path(inputs(archive.index, historical_sced, assumed_settlements, delay),
                              historical_sced, delay)
        verification = add_path(inputs(ledger.index, original, known, delay), original, delay)
        if not np.allclose(verification.actual, ledger.actual.reindex(verification.index), atol=1e-5, rtol=0):
            raise ValueError("Original-release ledgers disagree")
        train = historical.loc[historical.label_posted.le(CUTOFF)]
        test = historical.loc[historical.index >= CUTOFF]
        both = pd.concat([test.assign(sample="archive"), verification.assign(sample="original_release")])
        folder = output / f"delay_{delay}min"
        folder.mkdir(exist_ok=True)
        options = {"dispatch_tree": FEATURES, "recent_price_tree": FEATURES+PRICE_PATH,
                   "recent_grid_tree": FEATURES+PRICE_PATH+CAPACITY_PATH}
        for name, fields in options.items():
            both[name] = fit(train, both, fields, "actual", "dispatch_reference",
                             folder / f"{name}.joblib.gz").to_numpy()
        active = both.current.ge(150) | both.lag2.ge(150) | both.move15.abs().ge(50)
        both["gated_recent_grid"] = both.recent_grid_tree.where(active, both.dispatch_tree)
        for sample, frame in both.groupby("sample"):
            models = ["dispatch_reference", *options, "gated_recent_grid"]
            if sample == "original_release":
                controls = ledger.loc[frame.index]
                frame = frame.assign(north_sced=controls.north_sced, forward_rule=controls.combined_decay_and_adder)
                models += ["north_sced", "forward_rule"]
            rows.extend(compare(frame, events, models, delay, sample, folder))
        print(f"{delay}-minute buffer: {len(train)} fit, {len(test)} archive, {len(verification)} original",
              flush=True)
    pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hubs", "system", "releases", "market", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--settlements", type=Path, nargs="+", required=True)
    run(**vars(parser.parse_args()))
