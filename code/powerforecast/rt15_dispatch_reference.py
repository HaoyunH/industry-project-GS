"""Test a 2026 dispatch-centered price forecast with verified original-publication inputs."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .paper_rt15_historical_hubs import event_cohorts
from .paper_rt15_reserve_tail import complete_events
from .rt15_experiment import score
from .rt15_geography import PEERS, settlement_ledger
from .rt15_historical_model_families import calendar
from .rt15_system_basis import CUTOFF, fit, system_quarter
from .rt_dispatch import FIVE, QUARTER, TZ, time_utc
from .rt_grid_signals import read_payload

RAW_FIELDS = {"SystemLambda": "system_lambda", "RTRDPA": "energy_adder", "RTOLHSL": "supply_limit_mw",
              "RTOLLSL": "down_limit_mw"}
FEATURES = ["lag2", "peer2", "basis2", "old_system_basis", "system_lambda", "current", "move5", "move15",
            "prior_move5", "energy_adder", "upper_limit", "upper_change", "lower_limit", "hour_sin", "hour_cos",
            "weekday_sin", "weekday_cos"]
NORTH_FEATURES = [name for name in FEATURES if name not in ("peer2", "basis2")]


def original_sced(path):
    read = pd.read_csv(path, dtype={"adder_doc": str}, parse_dates=["run", "adder_posted"])
    rows = []
    for line in read.itertuples(index=False):
        raw = Path(line.raw_path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != line.adder_sha256:
            raise ValueError(f"SCED source changed for {line.adder_doc}")
        source, = read_payload(raw).itertuples(index=False)
        if time_utc(source.SCEDTimestamp, source.RepeatedHourFlag) != line.run or line.run > line.adder_posted:
            raise ValueError(f"Inconsistent run or release for {line.adder_doc}")
        rows.append({"run": line.run, "published": line.adder_posted, "doc": line.adder_doc,
                     "sha": line.adder_sha256, **{key: float(getattr(source, field)) for field, key in RAW_FIELDS.items()}})
    return pd.DataFrame(rows).sort_values("run", ignore_index=True)


def latest_available(issues, reports):
    arrivals = reports.sort_values(["usable_at", "run"])
    # A late-filed older run must never replace a newer run already available.
    arrivals = arrivals.loc[arrivals.run.eq(arrivals.run.cummax())]
    joined = pd.merge_asof(pd.DataFrame({"cutoff": issues}).astype({"cutoff": "datetime64[ns, UTC]"}), arrivals,
                           left_on="cutoff", right_on="usable_at", direction="backward").set_axis(issues)
    return joined.where(joined.cutoff - joined.run <= pd.Timedelta(minutes=10))


def inputs(issues, dispatch, settlements, delay, *, use_peers=True, inference=False):
    issues = pd.DatetimeIndex(issues).as_unit("ns")
    sources = dispatch.sort_values("run").copy()
    if sources.run.duplicated().any() or not np.isfinite(sources[list(RAW_FIELDS.values())]).all().all():
        raise ValueError("Invalid SCED chronology or values")
    simulated = sources.run + pd.Timedelta(minutes=delay)
    sources["usable_at"] = simulated.where(simulated >= sources.published, sources.published).astype("datetime64[ns, UTC]")
    ref = issues-2*QUARTER
    old = settlements.reindex(ref).set_axis(issues)
    label = settlements.reindex(issues)
    old_component = system_quarter(ref, sources).set_axis(issues)
    # Require the old component's participating execution reports to have arrived.
    # A chronologically later SCED run must have covered its right boundary.
    runs = pd.DatetimeIndex(sources.run)
    active = runs.searchsorted(ref, side="right")-1
    next_position = runs.searchsorted(ref+QUARTER, side="left")
    ready_ns = sources.usable_at.array.asi8
    last_ready_at = pd.to_datetime([ready_ns[a:b+1].max() if a >= 0 and b < len(sources) else pd.NaT.value
                                   for a, b in zip(active, next_position)], utc=True)
    older_ready = pd.Series(last_ready_at <= issues, index=issues)
    views = [latest_available(issues-k*FIVE, sources).set_axis(issues) for k in range(4)]
    now, one, two, prev = views
    adjust = lambda view: view.system_lambda + view.energy_adder
    local = issues.tz_convert(TZ)
    output = pd.DataFrame({"actual": label.HB_NORTH, "label_posted": label.settlement_posted, "lag2": old.HB_NORTH,
                           "older_settlement_posted": old.settlement_posted,
                           "system_lambda": now.system_lambda, "energy_adder": now.energy_adder,
                           "current": adjust(now), "move5": adjust(now)-adjust(one), "move15": adjust(now)-adjust(prev),
                           "prior_move5": adjust(one)-adjust(two), "upper_limit": now.supply_limit_mw,
                           "upper_change": now.supply_limit_mw-prev.supply_limit_mw, "lower_limit": now.down_limit_mw,
                           "old_system_basis": old.HB_NORTH-old_component.where(older_ready),
                           "minute_of_day": local.hour*60+local.minute, "weekday": local.dayofweek})
    if use_peers:
        output["peer2"] = old[PEERS].median(axis=1)
        output["basis2"] = output.lag2-output.peer2
    output["dispatch_reference"] = output.current+output.old_system_basis
    for k, view in enumerate(views):
        output[f"sced{k}_run"] = view.run
        output[f"sced{k}_posted"] = view.published
        if "doc" in sources:
            output[f"sced{k}_document"] = view.doc
            output[f"sced{k}_sha256"] = view.sha
    output["older_component_available_at"] = last_ready_at
    if "settlement_doc_id" in old:
        output["older_settlement_document"] = old.settlement_doc_id
        output["older_settlement_sha256"] = old.settlement_sha256
    keep = old.settlement_posted.le(issues)
    required = FEATURES if use_peers else NORTH_FEATURES
    if not inference:
        keep &= label.settlement_posted.ge(issues+QUARTER)
        required = required + ["actual"]
    return calendar(output.loc[keep]).dropna(subset=required)


def report_overlap(forecasts, delay):
    frame = forecasts.loc[forecasts["sample"].eq("archive")]
    live = forecasts.loc[forecasts["sample"].eq("verified_original")]
    fields = ["actual", "lag2", "current", "old_system_basis", "tree_older_anchor", "tree_dispatch_anchor"]
    matched = live[fields].join(frame[fields], how="inner", rsuffix="_archive")
    rows = []
    for field in fields:
        error = (matched[field] - matched[f"{field}_archive"]).abs()
        rows.append({"delay_minutes": delay, "field": field, "matched_quarters": len(error),
                     "within_1e_minus_8": int(error.le(1e-8).sum()), "max_difference": error.max()})
    return rows


def run(hubs, system, releases, settlements, market, frozen, output):
    output.mkdir(parents=True, exist_ok=True)
    archive = pd.read_parquet(hubs)
    modeled = archive.assign(settlement_posted=archive.index+2*QUARTER)
    dispatch = pd.read_parquet(system).assign(published=lambda frame: frame.run)
    current = original_sced(releases)
    observed = (pd.concat([settlement_ledger(folder) for folder in settlements]).sort_values("settlement_posted")
                .drop_duplicates("issue_at_utc").set_index("issue_at_utc").sort_index())
    ledger = pd.read_parquet(market).set_index("issue_at_utc").sort_index()
    cases = event_cohorts(archive.HB_NORTH)
    candidates = cases.loc[cases.event_start.ge(CUTOFF)]
    rows, overlap = [], []
    for delay in (1, 5):
        all_data = inputs(archive.index, dispatch, modeled, delay)
        train = all_data.loc[all_data.label_posted.le(CUTOFF)]
        test = all_data.loc[all_data.index >= CUTOFF]
        original = inputs(ledger.index, current, observed, delay)
        if not np.allclose(original.actual, ledger.actual.reindex(original.index), rtol=0, atol=.00001):
            raise ValueError("First original settlement prices differ across ledgers")
        forecasts = pd.concat([test.assign(sample="archive"), original.assign(sample="verified_original")])
        folder = output / f"delay_{delay}min"
        folder.mkdir(exist_ok=True)
        names = ["lag2", "dispatch_reference", "tree_older_anchor", "tree_dispatch_anchor"]
        for model, anchor in (("tree_older_anchor", "lag2"), ("tree_dispatch_anchor", "dispatch_reference")):
            forecasts[model] = fit(train, forecasts, FEATURES, "actual", anchor, folder / f"{model}.joblib.gz").to_numpy()
        overlap.extend(report_overlap(forecasts, delay))
        for sample, frame in forecasts.groupby("sample"):
            frame = frame.copy()
            if sample == "verified_original":
                comparison = ledger.loc[frame.index]
                extra = {"original_latest_north": comparison.north_sced,
                         "original_stress": comparison.stress, "original_combined": comparison.combined_decay_and_adder}
            else:
                ref = pd.read_parquet(frozen / f"lag{delay}_predictions.parquet")
                frame = frame.loc[frame.index.intersection(ref.index)]
                extra = {"frozen_weighted": ref.spike_weighted_when_active.reindex(frame.index),
                         "frozen_components": ref.two_part_base.reindex(frame.index)}
            frame = frame.assign(**extra)
            events = complete_events(candidates, frame.index)
            phases = events.merge(frame.reset_index(names="quarter"), on="quarter", validate="many_to_one")
            regions = {"all": frame, "above_200": frame.loc[frame.actual.gt(200)], **dict(list(phases.groupby("phase")))}
            if sample == "verified_original":
                stress_start = pd.Timestamp("2026-11-11", tz=TZ).tz_convert("UTC")
                stress_end = stress_start + pd.Timedelta(days=1)
                regions.update(stress_day=frame.loc[frame.index < stress_end], quiet=frame.loc[frame.index >= stress_end])
            for phase, block in regions.items():
                if len(block):
                    rows.extend({"delay_minutes": delay, "sample": sample, "phase": phase, "model": name,
                                 "train_n": len(train), "whole_episodes": events.event_start.nunique(),
                                 **score(block.actual.to_numpy(), block[name].to_numpy())} for name in names+list(extra))
            phases.to_csv(folder / f"{sample}_event_phases.csv", index=False)
            frame.to_parquet(folder / f"{sample}_predictions.parquet")
    pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(overlap).to_csv(output / "publication_overlap.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("hubs", "system", "releases", "market", "frozen", "output"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--settlements", type=Path, nargs="+", required=True)
    run(**vars(parser.parse_args()))
