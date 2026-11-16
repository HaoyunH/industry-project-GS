"""Measure what original ERCOT releases reveal five and ten minutes into delivery."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .rt15_experiment import score
from .rt15_forward_basis import combine
from .rt15_prior_quarter import combine_sced_adders, dispatch_history
from .rt15_sequence_research import event_phases
from .rt_dispatch import FIVE, QUARTER

STALE = pd.Timedelta(minutes=8)


def observed_area(start, cutoff, dispatch):
    """Carry published dispatch forward only as far as the requested cutoff."""
    history = dispatch.loc[dispatch.published.le(cutoff) & dispatch.run.le(cutoff)
                           & dispatch.run.ge(start-STALE)]
    active = history.run.searchsorted(start, side="right") - 1
    if active < 0:
        return None
    history = history.iloc[active:]
    changes = history.run.to_list()
    beginnings = [start, *changes[1:]]
    endings = [*changes[1:], cutoff]
    if max(stop-change for change, stop in zip(changes, endings)) > STALE:
        return None
    duration = np.array([(end-begin).total_seconds() for begin, end in zip(beginnings, endings)])
    return {"past_price_seconds": duration @ history.lmp.to_numpy(),
            "latest_adjusted_dispatch": history.lmp.iloc[-1],
            "latest_dispatch_run": history.run.iloc[-1],
            "last_dispatch_publication": history.published.max(),
            "dispatch_docs": "|".join(history.doc_id.astype(str)),
            "dispatch_hashes": "|".join(history.sha256)}


def replay(panel, dispatch, paired):
    periods = pd.DatetimeIndex([row[0] for row in paired])
    results = []
    for q in panel.itertuples(index=False):
        issue = q.issue_at_utc
        ends = [issue + i*FIVE for i in (1, 2, 3)]
        for offset in (0, 1, 2):
            cutoff = issue + offset*FIVE
            observed = observed_area(issue, cutoff, dispatch)
            if observed is None or q.actual_published_at <= cutoff:
                continue
            eligible = paired[periods.searchsorted(cutoff-QUARTER):
                              periods.searchsorted(cutoff, side="right")]
            for publish, run, rows, _, north in reversed(eligible):
                upcoming = rows.lmp.reindex(ends[offset:])
                if upcoming.notna().all():
                    break
            else:
                continue
            area = observed["past_price_seconds"]
            remaining_seconds = (ends[-1]-cutoff).total_seconds()
            full_seconds = QUARTER.total_seconds()
            results.append({"issue_at_utc": issue, "cutoff_at_utc": cutoff, "minutes_elapsed": offset*5,
                            "minutes_to_end": 15-offset*5, "actual": q.actual,
                            "first_settlement_post": q.actual_published_at, **observed,
                            "forward_pair_publish": publish, "forward_run": run,
                            "forward_north_document": north[1], "forward_north_hash": north[2],
                            "frozen_quarter_start_stress": q.stress,
                            "frozen_quarter_start_regional": q.existing_regional_rule,
                            "frozen_quarter_start_combined": q.combined_decay_and_adder,
                            "observed_and_carry_latest": (area + remaining_seconds
                                                          * observed["latest_adjusted_dispatch"])/full_seconds,
                            "observed_and_rtd_remainder": (area+upcoming.sum()*FIVE.total_seconds())/full_seconds})
    result = pd.DataFrame(results)
    if not (result.last_dispatch_publication.le(result.cutoff_at_utc)
            & result.forward_pair_publish.le(result.cutoff_at_utc)
            & result.first_settlement_post.gt(result.cutoff_at_utc)).all():
        raise ValueError("A scoring label or late report entered an update")
    return result


def summarize(result, market, out):
    all_offsets = result.groupby("issue_at_utc").minutes_elapsed.nunique().eq(3)
    matched = result.loc[result.issue_at_utc.isin(all_offsets.index[all_offsets])].copy()
    labels = market[["issue_at_utc", "actual"]].sort_values("issue_at_utc")
    start = pd.Timestamp("2026-11-11T06:00Z")
    quiet = start + pd.Timedelta(days=1)
    later = quiet + pd.Timedelta(days=3)
    windows = {
        "spike_day": labels.issue_at_utc.ge(start) & labels.issue_at_utc.lt(quiet),
        "quiet": labels.issue_at_utc.ge(quiet) & labels.issue_at_utc.lt(later),
        "later": labels.issue_at_utc.ge(later),
        **event_phases(labels),
    }
    models = ["frozen_quarter_start_stress", "frozen_quarter_start_regional", "frozen_quarter_start_combined",
              "observed_and_carry_latest", "observed_and_rtd_remainder"]
    metrics = []
    for phase, keep in windows.items():
        subset = matched.loc[matched.issue_at_utc.isin(labels.loc[keep, "issue_at_utc"])]
        for when, points in subset.groupby("minutes_elapsed"):
            for model in models:
                metrics.append({"phase": phase, "minutes_elapsed": when, "model": model,
                                **score(points.actual.to_numpy(), points[model].to_numpy())})
    matched.to_parquet(out / "matched_predictions.parquet", index=False)
    result.to_parquet(out / "all_verified_predictions.parquet", index=False)
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    event = matched.loc[matched.issue_at_utc.between(pd.Timestamp("2026-11-12T02:30Z"),
                                                    pd.Timestamp("2026-11-12T04:45Z"))]
    event.to_csv(out / "event_updates.csv", index=False)
    print(len(matched)//3, "matched quarters out of", len(market), flush=True)


def early_latency(market, dispatch, output):
    offsets = (0, 15, 30, 60, 120)
    data = []
    for row in market.itertuples(index=False):
        for offset in offsets:
            cutoff = row.issue_at_utc + pd.Timedelta(seconds=offset)
            report = observed_area(row.issue_at_utc, cutoff, dispatch)
            if report is None or row.actual_published_at <= cutoff:
                continue
            estimate = (report["past_price_seconds"] + (900-offset)*report["latest_adjusted_dispatch"])/900
            data.append({"issue_at_utc": row.issue_at_utc, "cutoff_at_utc": cutoff, "seconds_elapsed": offset,
                         "actual": row.actual, "carry_dispatch": estimate, "quarter_start_stress": row.stress,
                         "quarter_start_combined": row.combined_decay_and_adder, **report})
    data = pd.DataFrame(data)
    common = data.groupby("issue_at_utc").seconds_elapsed.nunique().eq(len(offsets))
    data = data.loc[data.issue_at_utc.isin(common.index[common])].copy()
    if not data.last_dispatch_publication.le(data.cutoff_at_utc).all():
        raise ValueError("Sub-minute latency comparison contains a future release")
    start = pd.Timestamp("2026-11-11T06:00Z")
    end = start + pd.Timedelta(days=1)
    late = end + pd.Timedelta(days=3)
    data["split"] = np.select([data.issue_at_utc.lt(end), data.issue_at_utc.lt(late)],
                              ["spike_day", "quiet"], default="later")
    data.to_parquet(output / "early_latency_predictions.parquet", index=False)
    rows = [{"phase": phase, "seconds_elapsed": offset, "model": name,
             **score(frame.actual.to_numpy(), frame[name].to_numpy())}
            for (phase, offset), frame in data.groupby(["split", "seconds_elapsed"])
            for name in ("carry_dispatch", "quarter_start_stress", "quarter_start_combined")]
    pd.DataFrame(rows).to_csv(output / "early_latency_metrics.csv", index=False)
    data.loc[data.issue_at_utc.eq(pd.Timestamp("2026-11-12T04:15Z"))].to_csv(
        output / "reversal_first_two_minutes.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "dispatch", "adder-ledger", "system-folder", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--north", type=Path, required=True, nargs="+")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ledger = pd.read_csv(args.adder_ledger, parse_dates=["run", "adder_posted"], dtype={"adder_doc": str})
    published = combine_sced_adders(dispatch_history([args.dispatch]), ledger)
    market = pd.read_parquet(args.panel)
    forecasts = replay(market, published, combine(args.system_folder, args.north))
    summarize(forecasts, market, args.output)
    early_latency(market, published, args.output)
