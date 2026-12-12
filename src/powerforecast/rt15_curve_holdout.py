"""Replay a North-only price curve with archived publication and receipt timestamps."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .paper_rt15_historical_hubs import event_cohorts
from .paper_rt15_reserve_tail import complete_events
from .rt15_dispatch_reference import NORTH_FEATURES, RAW_FIELDS, inputs, original_sced
from .rt15_five_minute_curve import STEPS, forecasts, make_targets, summarize
from .rt15_forward_archive import DEVELOPMENT
from .rt15_forward_holdout import COLLECTED, INTERVAL, PUBLISHED, load
from .rt15_system_basis import CUTOFF
from .rt_dispatch import QUARTER

FIELDS = {"system_lambda": "system_lambda", "rtrdpa": "energy_adder",
          "rtolhsl": "supply_limit_mw", "rtollsl": "down_limit_mw"}
MODELS = ["reference", "direct", "quarter_components", "curve_components", "gated_drop_curve"]


def earliest(rows, columns):
    conflicts = rows.groupby(INTERVAL)[columns].nunique(dropna=False).gt(1).any(axis=1)
    if conflicts.any():
        raise ValueError(f"Conflicting archived rows for {conflicts.index[conflicts][0]}")
    return rows.sort_values([PUBLISHED, COLLECTED]).drop_duplicates(INTERVAL).set_index(INTERVAL).sort_index()


def source_frames(mirror, clock):
    adders = earliest(mirror.loc[mirror.kind.eq("adders")], [PUBLISHED, *FIELDS])
    labels = earliest(mirror.loc[mirror.kind.eq("settlement")], [PUBLISHED, "spp"])
    dispatch = adders[[*FIELDS, clock, "batch_sha256"]].rename(
        columns=FIELDS | {clock: "published", "batch_sha256": "sha"}).rename_axis("run").reset_index()
    # The mirror gives original publication and receipt, but no ERCOT document ID.
    dispatch["doc"] = pd.NA
    settlements = labels[["spp", clock, "batch_sha256"]].rename(
        columns={"spp": "HB_NORTH", clock: "settlement_posted", "batch_sha256": "settlement_sha256"})
    settlements["settlement_doc_id"] = pd.NA
    return dispatch, settlements


def validate(mirror, hubs, direct, output):
    dispatch, labels = source_frames(mirror, PUBLISHED)
    if not np.allclose(labels.HB_NORTH, hubs.HB_NORTH.reindex(labels.index), rtol=0, atol=1e-5):
        raise ValueError("Archived settlement prices differ from the annual ERCOT report")
    overlap = dispatch.merge(direct, on="run", suffixes=("_mirror", "_ercot"), validate="one_to_one")
    if overlap.empty or not overlap.published_mirror.eq(overlap.published_ercot).all():
        raise ValueError("Adders report timestamps fail direct archive comparison")
    columns = list(RAW_FIELDS.values())
    if not np.allclose(overlap[[name+"_mirror" for name in columns]], overlap[[name+"_ercot" for name in columns]],
                       atol=1e-5, rtol=0):
        raise ValueError("Adders report values disagree with direct ERCOT archive")
    overlap.to_csv(output / "direct_dispatch_overlap.csv", index=False)


def run(hubs, system, mirror, supplement, direct, output):
    output.mkdir(parents=True, exist_ok=True)
    archive = pd.read_parquet(hubs)
    dispatch = pd.read_parquet(system).assign(published=lambda frame: frame.run)
    modeled = archive.assign(settlement_posted=archive.index+2*QUARTER)
    history = load(mirror, rejected_path=output / "rejected_mirror_rows.csv")
    if supplement:
        history = pd.concat([history, load(supplement)], ignore_index=True)
    validate(history, archive, original_sced(direct), output)
    episode_phases = event_cohorts(archive.HB_NORTH)
    independent = episode_phases.loc[episode_phases.event_start.ge(pd.Timestamp("2026-08-30", tz="UTC"))
                                     & episode_phases.event_start.lt(DEVELOPMENT)]
    issues = pd.DatetimeIndex(history.loc[history.kind.eq("settlement"), INTERVAL].unique()).sort_values()
    issues = issues[issues < pd.Timestamp("2026-11-01", tz="UTC")]
    targets = make_targets(archive.index, dispatch)
    comparisons, coverage = [], []
    for delay in (1, 5):
        eligible = inputs(archive.index, dispatch, modeled, delay, use_peers=False).join(targets)
        eligible["basis_actual"] = eligible.actual-eligible.system_actual
        train = eligible.loc[eligible.label_posted.le(CUTOFF)].dropna(subset=STEPS+["basis_actual"])
        archive_reference = eligible.loc[eligible.index >= CUTOFF]
        sources = {"archive_north": archive_reference}
        for clock in (PUBLISHED, COLLECTED):
            reports, labels = source_frames(history, clock)
            sample = inputs(issues, reports, labels, delay, use_peers=False)
            if not np.allclose(sample.actual, archive.HB_NORTH.reindex(sample.index), atol=1e-5, rtol=0):
                raise ValueError("Replay labels differ from the UTC market archive")
            sources[clock] = sample
            for event, group in independent.groupby("event_start"):
                right = group.quarter.max()
                required = pd.date_range(event, right, freq=QUARTER)
                missing = required.difference(sample.index)
                coverage.append({"delay": delay, "clock": clock, "event_start": event,
                                 "required_quarters": len(required), "matched_quarters": len(required)-len(missing),
                                 "whole": missing.empty, "missing": "|".join(ts.isoformat() for ts in missing)})
        both_clocks = sources[PUBLISHED].index.intersection(sources[COLLECTED].index)
        for clock in (PUBLISHED, COLLECTED):
            sources[f"{clock}_matched_clocks"] = sources[clock].loc[both_clocks]
        folder = output / f"delay_{delay}min"
        folder.mkdir(exist_ok=True)
        panel = pd.concat([frame.assign(sample=source) for source, frame in sources.items()])
        predictions = forecasts(train, panel, folder, features=NORTH_FEATURES)
        panel = pd.concat([panel, predictions], axis=1)
        for source, frame in panel.groupby("sample"):
            if source != "archive_north":
                whole = complete_events(independent, frame.index)
                inside = pd.DatetimeIndex([])
                for event, group in whole.groupby("event_start"):
                    inside = inside.union(pd.date_range(event, group.quarter.max(), freq=QUARTER))
                # Report point scores only in wholly covered independent episodes.
                frame.to_parquet(folder / f"{source}_all_eligible.parquet")
                frame = frame.loc[frame.index.intersection(inside)]
            cases = independent if source != "archive_north" else episode_phases.loc[
                episode_phases.event_start.ge(CUTOFF)]
            if not frame.empty:
                comparisons.extend(dict(row, delay_minutes=delay, train_n=len(train))
                                   for row in summarize(frame, cases, MODELS, folder, source))
    pd.DataFrame(comparisons).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(coverage).to_csv(output / "coverage.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hubs", "system", "mirror", "direct", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--supplement", type=Path)
    run(**vars(parser.parse_args()))
