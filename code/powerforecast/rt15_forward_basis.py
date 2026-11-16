"""Pair original system and North Hub look-ahead prices from identical RTD runs."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .rt15_capacity_outlook import parse
from .rt15_experiment import score
from .rt15_fundamentals import listing
from .rt15_geography import north_reversal, regional_reversal
from .rt15_sequence_research import event_phases
from .rt_dispatch import FIVE, QUARTER


def combine(system_folder, north_paths):
    docs = listing(13222, system_folder / "listing.json").set_index("DocID").posted
    outlook = {}
    for file in (system_folder / "raw").glob("*.zip"):
        blob = file.read_bytes()
        posted = docs.loc[file.stem]
        run, values = parse(blob, posted, ("SystemLambda", "RTRDPA"), "IERepeatedHourFlag")
        if run not in outlook or posted < outlook[run][0]:
            outlook[run] = posted, values, file.stem, hashlib.sha256(blob).hexdigest()
    north = pd.concat([pd.read_parquet(path) for path in north_paths], ignore_index=True)
    north = north.sort_values("published").drop_duplicates(["run", "ending"])
    paired = []
    for run, group in north.groupby("run", sort=True):
        if run not in outlook:
            continue
        posted, components, document, digest = outlook[run]
        lmp_posted, = group.published.unique()
        lmp_doc, = group.doc_id.unique()
        lmp_sha, = group.sha256.unique()
        if run > lmp_posted:
            raise ValueError(f"Run later than North Hub report for {run}")
        points = group.set_index("ending")[["lmp"]].join(components, how="inner")
        points["system_projected"] = points.SystemLambda + points.RTRDPA
        points["north_minus_projected_system"] = points.lmp - points.system_projected
        paired.append((max(posted, lmp_posted), run, points, (posted, document, digest),
                       (lmp_posted, lmp_doc, lmp_sha)))
    return sorted(paired, key=lambda row: row[0])


def as_of(market, paired, *, receipt_delay=pd.Timedelta(0)):
    clock = pd.DatetimeIndex([row[0] for row in paired])
    records = []
    for row in market.itertuples(index=False):
        issue = row.issue_at_utc
        starts = clock.searchsorted(issue-QUARTER)
        stop = clock.searchsorted(issue-receipt_delay, side="right")
        ends = [issue + step*FIVE for step in (1, 2, 3)]
        selected = []
        for combined_at, run, table, system, north in reversed(paired[starts:stop]):
            point = table.reindex(ends)
            if point.isna().any().any():
                continue
            selected.append((combined_at, run, point.mean(), system, north))
            if len(selected) == 2:
                break
        if not selected:
            continue
        result = {"issue_at_utc": issue, "paired_revision": len(selected) == 2}
        for name, (posted, run, values, system, price) in zip(("current", "previous"), selected):
            result.update({f"{name}_eligible_at": posted, f"{name}_run_at": run,
                           f"{name}_system_post": system[0], f"{name}_system_doc": system[1],
                           f"{name}_system_sha": system[2], f"{name}_north_post": price[0],
                           f"{name}_north_doc": price[1], f"{name}_north_sha": price[2],
                           **values.add_prefix(f"{name}_").to_dict()})
        records.append(result)
    if not records:
        return market.iloc[:0].copy()
    return market.merge(pd.DataFrame(records), on="issue_at_utc", validate="one_to_one")


def component_candidates(data):
    system = data.current_SystemLambda - data.previous_SystemLambda
    basis = data.current_north_minus_projected_system - data.previous_north_minus_projected_system
    revision = data.paired_revision & data.SystemLambda.ge(200) & system.lt(0)
    both_down = revision & basis.lt(0)
    # The public RTD display describes adder-inclusive indicative prices.
    # This alternative assumes the same convention in the original CSV.
    controlled_adder = data.current_lmp - data.current_RTRDPA + data.RTRDPA
    # If the CSV excludes the projected adder, form the same sensitivity with
    # the current LMP as the energy-only price and then add the observed adder.
    raw_lmp_revision = data.current_lmp - data.previous_lmp
    excluded_basis = raw_lmp_revision - system
    excludes_adder = (data.current_lmp + data.RTRDPA + .5 * raw_lmp_revision).where(
        revision & excluded_basis.lt(0), data.prior_stress_rule)
    return {
        "paired_raw_north_lookahead": data.current_lmp,
        "paired_north_lookahead_plus_adder": data.current_lmp + data.current_RTRDPA,
        "component_negative_revision": (data.current_lmp+.5*(system+basis)).where(both_down, data.prior_stress_rule),
        "replace_forward_adder_on_falling_system": controlled_adder.where(revision, data.prior_stress_rule),
        "combined_decay_and_adder": (controlled_adder+.5*(system+basis)).where(
            both_down, data.prior_stress_rule),
        "combined_decay_csv_excludes_adder": excludes_adder,
    }


def candidates(data):
    return {
        "dispatch": data.sced_last,
        "stress": data.prior_stress_rule,
        "existing_north_rule": north_reversal(data),
        "existing_regional_rule": regional_reversal(data),
        **component_candidates(data),
    }


def run(panel, system_folder, north, output):
    output.mkdir(parents=True, exist_ok=True)
    market = pd.read_parquet(panel)
    original = pd.read_parquet(system_folder / "admitted_system_outlook.parquet",
                               columns=["issue_at_utc", "RTRDPA", "adders_published_at_utc"])
    original = original.rename(columns={"adders_published_at_utc": "energy_adder_posted_at"})
    data = as_of(market.merge(original, on="issue_at_utc", validate="one_to_one"),
                 combine(system_folder, north))
    if not data.energy_adder_posted_at.le(data.issue_at_utc).all():
        raise ValueError("Future observed adder in paired RTD input")
    if not data.current_eligible_at.le(data.issue_at_utc).all():
        raise ValueError("Future report in paired RTD features")
    before = data.paired_revision
    if not data.loc[before, "previous_eligible_at"].lt(data.loc[before, "current_eligible_at"]).all():
        raise ValueError("Invalid indicative report revision order")
    system_diff = data.current_SystemLambda-data.previous_SystemLambda
    basis_diff = data.current_north_minus_projected_system-data.previous_north_minus_projected_system
    estimates = candidates(data)
    data = data.assign(system_revision=system_diff, basis_revision=basis_diff, **estimates)
    rows = []
    event = pd.Timestamp("2026-11-11T06:00Z")
    quiet = event + pd.Timedelta(days=1)
    later = quiet + pd.Timedelta(days=3)
    windows = {"spike_day": data.issue_at_utc.ge(event) & data.issue_at_utc.lt(quiet),
               "quiet": data.issue_at_utc.ge(quiet) & data.issue_at_utc.lt(later),
               "later": data.issue_at_utc.ge(later)}
    windows.update(event_phases(data))
    for phase, keep in windows.items():
        sample = data.loc[keep]
        if sample.empty:
            continue
        for model in estimates:
            rows.append({"phase": phase, "model": model, "paired_revisions": int(sample.paired_revision.sum()),
                         **score(sample.actual.to_numpy(), sample[model].to_numpy())})
    pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
    data.to_parquet(output / "admitted_forward_basis.parquet", index=False)
    event_cols = ["issue_at_utc", "actual", "current_eligible_at", "previous_eligible_at",
                  "current_SystemLambda", "current_RTRDPA", "current_north_minus_projected_system",
                  "system_revision", "basis_revision", *estimates]
    data.loc[windows["spike_day"], event_cols].to_csv(output / "event_predictions.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "system-folder", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--north", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    run(args.panel, args.system_folder, args.north, args.output)
