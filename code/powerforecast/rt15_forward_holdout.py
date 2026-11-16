"""Replay frozen ERCOT look-ahead rules on independent whole spike episodes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .paper_rt15_historical_hubs import event_cohorts
from .rt15_experiment import score
from .rt15_forward_archive import windows
from .rt15_geography import HUBS, NORTH, PEERS, north_reversal, regional_reversal
from .rt_dispatch import FIVE, QUARTER

PUBLISHED = "source_published_at_utc"
COLLECTED = "collected_at_utc"
INTERVAL = "interval_start_utc"
RUN = "rtd_timestamp_utc"


def load(folder, peers=None, *, rejected_path=None):
    blocks = []
    clock_rejections = []
    for root in (folder, peers):
        if root is None:
            continue
        manifest = pd.read_csv(root / "source_manifest.csv", parse_dates=["event", "start", "end"])
        for item in manifest.itertuples(index=False):
            raw = (root / item.file).read_bytes()
            if hashlib.sha256(raw).hexdigest() != item.sha256:
                raise ValueError(f"Archive response changed: {item.file}")
            frame = pd.DataFrame(json.loads(raw)["rows"])
            if frame.empty:
                continue
            for col in (INTERVAL, PUBLISHED, COLLECTED, RUN):
                if col in frame:
                    frame[col] = pd.to_datetime(frame[col], utc=True, format="mixed").astype("datetime64[ns, UTC]")
            if (not frame[INTERVAL].between(item.start, item.end, inclusive="left").all()
                    or (pd.notna(item.node) and not frame.node.eq(item.node).all())
                    or not frame.iso.eq("ERCOT").all()):
                raise ValueError(f"Archive request disagrees with rows in {item.file}")
            if item.kind == "outlook" and not (frame[RUN].le(frame[PUBLISHED])
                                                & frame[INTERVAL].eq(frame[RUN].dt.floor("5min")
                                                                     + (frame.interval_id-1)*FIVE)).all():
                raise ValueError(f"Outlook run or interval mismatch in {item.file}")
            frame = frame.assign(kind=item.kind, event=item.event, batch_sha256=item.sha256)
            received_before_post = frame[COLLECTED].lt(frame[PUBLISHED])
            clock_rejections.append(frame.loc[received_before_post])
            blocks.append(frame.loc[~received_before_post])
    if rejected_path is not None:
        pd.concat(clock_rejections, ignore_index=True).to_csv(rejected_path, index=False)
    return pd.concat(blocks, ignore_index=True)


def visible(rows, issue, clock):
    return rows.loc[rows[clock].le(issue)]


def dispatch_runs(rows, issue, clock, hubs):
    records = visible(rows, issue, clock)
    records = records.loc[records[INTERVAL].between(issue-5*FIVE, issue)
                          & records[INTERVAL].le(records[PUBLISHED])]
    values = records.pivot(index=INTERVAL, columns="node", values="lmp_total").reindex(columns=hubs).dropna()
    values = values.sort_index().tail(3)
    if len(values) != 3 or values.index[-1] < issue-QUARTER:
        return None, None
    return values, records.loc[records[INTERVAL].isin(values.index)]


def outlook_runs(rows, issue, clock, hubs, *, quarters=1, target_start=None):
    targets = pd.date_range(issue if target_start is None else target_start, periods=3*quarters, freq=FIVE)
    records = visible(rows, issue, clock)
    records = records.loc[records[INTERVAL].isin(targets) & records[PUBLISHED].ge(issue-QUARTER)]
    chosen = []
    for run, group in records.groupby(RUN, sort=True):
        prices = group.pivot(index=INTERVAL, columns="node", values="lmp").reindex(index=targets, columns=hubs)
        if prices.notna().all().all():
            last_publication = group[PUBLISHED].max()
            chosen.append((run, last_publication, group[COLLECTED].max(), prices, group))
    return chosen[-2:]


def row_forecast(issue, observations, forecasts, adders, actual, clock, hubs):
    recent, dispatch_sources = dispatch_runs(observations, issue, clock, hubs)
    outlook = outlook_runs(forecasts, issue, clock, hubs)
    adder = visible(adders, issue, clock)
    adder = adder.loc[adder[INTERVAL].le(adder[PUBLISHED]) & adder[INTERVAL].ge(issue-QUARTER)]
    if recent is None or not outlook or adder.empty or actual is None:
        return None
    signal = adder.sort_values([INTERVAL, PUBLISHED]).iloc[-1]
    current = outlook[-1]
    previous = outlook[0]
    has_revision = len(outlook) == 2
    north_reference = recent[NORTH].iloc[-1]
    north_move = north_reference - recent[NORTH].mean()
    average = [view[3].mean() for view in (current, previous)]
    north_rtd, earlier_north = [view[NORTH] for view in average]
    revision = north_rtd-earlier_north
    stress = north_reference
    if signal.system_lambda >= 200:
        stress += .25*(north_rtd-north_reference) + .5*max(north_move, 0)
    row = {"issue_at_utc": issue, "actual": actual.spp, "actual_posted": actual[PUBLISHED],
           "actual_sha256": actual.batch_sha256, "dispatch": north_reference,
           "dispatch_run": recent.index[-1], "dispatch_last_posted": dispatch_sources[PUBLISHED].max(),
           "SystemLambda": signal.system_lambda, "adder_run": signal[INTERVAL],
           "adder_posted": signal[PUBLISHED], "adder_sha256": signal.batch_sha256,
           "north_sced": north_reference, "north_rtd": north_rtd, "north_rtd_revision": revision,
           "revision_available": int(has_revision), "prior_stress_rule": stress,
           "current_run": current[0], "current_post": current[1], "current_collected": current[2],
           "previous_run": previous[0] if has_revision else pd.NaT,
           "previous_post": previous[1] if has_revision else pd.NaT,
           "previous_collected": previous[2] if has_revision else pd.NaT,
           "current_outlook_sha256": "|".join(sorted(current[4].batch_sha256.unique())),
           "previous_outlook_sha256": "|".join(sorted(previous[4].batch_sha256.unique())) if has_revision else None,
           "dispatch_sha256": "|".join(sorted(dispatch_sources.batch_sha256.unique()))}
    if len(hubs) == 4:
        peer_sced = recent[PEERS].median(axis=1).iloc[-1]
        peer_rtd, past_peer = [view[3][PEERS].median(axis=1).mean() for view in (current, previous)]
        peer_revision = peer_rtd-past_peer
        row.update(peer_rtd=peer_rtd, peer_rtd_revision=peer_revision,
                   basis_sced=north_reference-peer_sced, basis_rtd_revision=revision-peer_revision)
    return row


def archive_overlap(data, originals, output):
    vendor = data.loc[data.kind.eq("outlook") & data.node.eq(NORTH)].drop_duplicates([RUN, INTERVAL])
    indexed = vendor.set_index([RUN, INTERVAL])
    direct = pd.concat([pd.read_parquet(p) for p in originals], ignore_index=True)
    direct = direct.sort_values("published").drop_duplicates(["run", "ending"])
    direct[INTERVAL] = direct.ending-FIVE
    merged = direct.rename(columns={"run": RUN}).join(
        indexed[["lmp", PUBLISHED, "batch_sha256"]], on=[RUN, INTERVAL], rsuffix="_mirror", how="inner")
    if (merged.empty or not np.allclose(merged.lmp, merged.lmp_mirror, atol=.00001, rtol=0)
            or not merged.published.eq(merged[PUBLISHED]).all()):
        raise ValueError("Third-party forecast values or publication clocks fail direct original overlap")
    merged.to_csv(output / "direct_rtd_overlap.csv", index=False)


def score_sample(panel, phases, names, folder):
    metrics = []
    for sample, frame in panel.groupby("sample"):
        episodes = phases.merge(frame, left_on=["event_start", "quarter"],
                                right_on=["event", "issue_at_utc"], validate="many_to_one")
        episodes.to_csv(folder / f"{sample}_phases.csv", index=False)
        blocks = {"windows": frame, "above_200": frame.loc[frame.actual.gt(200)],
                  **dict(list(episodes.groupby("phase")))}
        metrics.extend({"sample": sample, "phase": phase, "events": values.event.nunique(),
                        "model": model, **score(values.actual.to_numpy(), values[model].to_numpy())}
                       for phase, values in blocks.items() if len(values) for model in names)
    return metrics


def run(hub_archive, folder, originals, peers=None):
    archive = pd.read_parquet(hub_archive)
    phases = event_cohorts(archive.HB_NORTH)
    data = load(folder, peers, rejected_path=folder / "rejected_clock_rows.csv")
    archive_overlap(data, originals, folder)
    hubs = HUBS if peers else [NORTH]
    coverage, metrics = [], []
    for clock in (PUBLISHED, COLLECTED):
        output = folder / clock
        output.mkdir(exist_ok=True)
        admitted = []
        for event, start, end, development in windows(archive):
            group = data.loc[data.event.eq(event)]
            feeds = {kind: rows for kind, rows in group.groupby("kind")}
            if set(feeds) != {"outlook", "dispatch", "settlement", "adders"}:
                coverage.append({"clock": clock, "event": event, "admitted_quarters": 0,
                                 "complete": False, "reason": "missing_feed"})
                continue
            labels = feeds["settlement"].sort_values(PUBLISHED).drop_duplicates(INTERVAL).set_index(INTERVAL)
            labels = labels.loc[labels[PUBLISHED].ge(labels.index+QUARTER)]
            if not np.allclose(labels.spp, archive.HB_NORTH.reindex(labels.index), atol=.00001, rtol=0):
                raise ValueError(f"Mirrored first settlements differ from the annual archive for {event}")
            # The request begins before the scoring window so initial features can use earlier dispatch runs.
            issues = pd.date_range(start+QUARTER, end-QUARTER, freq=QUARTER, inclusive="left")
            picked = []
            for issue in issues:
                row = row_forecast(issue, feeds["dispatch"], feeds["outlook"], feeds["adders"],
                                   labels.loc[issue] if issue in labels.index else None, clock, hubs)
                if row is not None:
                    picked.append(row)
            reversal, = phases.loc[phases.event_start.eq(event) & phases.phase.eq("first_sub_200"), "quarter"]
            needed = pd.date_range(event, reversal, freq=QUARTER)
            complete = set(needed).issubset(row["issue_at_utc"] for row in picked)
            coverage.append({"clock": clock, "event": event, "admitted_quarters": len(picked),
                             "two_lookahead_versions": sum(row["revision_available"] for row in picked),
                             "complete": complete, "reason": "" if complete else "missing_quarter"})
            admitted.extend(dict(row, event=event, sample="november_development" if development else "independent",
                                 whole_event=complete) for row in picked)
        if not admitted:
            continue
        panel = pd.DataFrame(admitted)
        panel["north_rule"] = north_reversal(panel)
        names = ["dispatch", "north_rtd", "prior_stress_rule", "north_rule"]
        if peers:
            panel["regional_rule"] = regional_reversal(panel)
            names.append("regional_rule")
        panel.to_parquet(output / "all_eligible_predictions.parquet", index=False)
        complete = panel.loc[panel.whole_event]
        metrics.extend(dict(row, clock=clock) for row in score_sample(complete, phases, names, output))
    pd.DataFrame(coverage).to_csv(folder / "coverage.csv", index=False)
    pd.DataFrame(metrics).to_csv(folder / "metrics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hub-archive", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--originals", type=Path, nargs="+", required=True)
    parser.add_argument("--peers", type=Path)
    run(**vars(parser.parse_args()))
