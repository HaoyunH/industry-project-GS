"""Compare capped North Hub forecast adjustments on whole 15-minute spike episodes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .paper_rt15_historical_hubs import event_cohorts
from .rt15_experiment import score
from .rt15_forward_archive import DEVELOPMENT, START
from .rt15_forward_holdout import COLLECTED, INTERVAL, PUBLISHED, load, outlook_runs, visible
from .rt15_geography import NORTH
from .rt15_reversal_confirmation import direct_outlook
from .rt_dispatch import QUARTER

MODELS = ["dispatch", "capped_level", "capped_agreement", "capped_overlap", "capped_reversal_tail"]


def corrections(anchor, latest, previous=None):
    result = dict.fromkeys(MODELS, anchor)
    if latest is None:
        return result
    level_gap = latest.mean() - anchor
    step = np.clip(.25 * level_gap, -50, 50)
    result["capped_level"] += step
    if previous is None:
        return result
    revisions = latest - previous
    revision = revisions.mean()
    if level_gap * revision > 0:
        result["capped_agreement"] += step
        result["capped_overlap"] += np.sign(step) * min(abs(step), .25 * abs(revision))
    if anchor >= 200 and level_gap < 0 and revision < 0 and (revisions[-2:] < 0).all():
        result["capped_reversal_tail"] += step
    return result


def forecasts(group, needed, clock, delay, prices):
    feeds = dict(list(group.groupby("kind")))
    if not {"dispatch", "settlement"}.issubset(feeds):
        return pd.DataFrame()
    labels = feeds["settlement"].sort_values(PUBLISHED).drop_duplicates(INTERVAL).set_index(INTERVAL)
    if (not labels[PUBLISHED].ge(labels.index + QUARTER).all()
            or not np.allclose(labels.spp, prices.reindex(labels.index), rtol=0, atol=.00001)):
        raise ValueError("Archived settlements disagree with official values or delivery timing")
    history = feeds["dispatch"].sort_values([INTERVAL, PUBLISHED, COLLECTED])
    outlook = feeds.get("outlook")
    rows = []
    for issue in needed:
        eligible_at = issue-delay
        dispatch = visible(history, eligible_at, clock)
        dispatch = dispatch.loc[dispatch[INTERVAL].between(issue-QUARTER, eligible_at)
                                & dispatch[INTERVAL].le(dispatch[PUBLISHED])]
        if issue not in labels.index or dispatch.empty:
            continue
        tick = dispatch.iloc[-1]
        label = labels.loc[issue]
        vintages = [] if outlook is None else outlook_runs(visible(outlook, eligible_at, clock), issue, clock, [NORTH])
        latest = vintages[-1][3][NORTH].to_numpy() if vintages else None
        previous = vintages[0][3][NORTH].to_numpy() if len(vintages) == 2 else None
        mark = {"issue_at_utc": issue, "actual": label.spp, "actual_posted": label[PUBLISHED],
                "actual_sha256": label.batch_sha256, "dispatch_run": tick[INTERVAL], "dispatch_available": tick[clock],
                "dispatch_sha256": tick.batch_sha256, "outlook_versions": len(vintages)}
        for name, version in zip(("latest", "previous"), reversed(vintages)):
            run, posted, collected, values, sources = version
            quotes = values[NORTH].to_numpy()
            mark.update({f"{name}_run": run, f"{name}_posted": posted, f"{name}_received": collected,
                         f"{name}_mean": float(quotes.mean()), f"{name}_sha256": "|".join(sorted(sources.batch_sha256.unique())),
                         **{f"{name}_{index}_quote": value for index, value in enumerate(quotes, start=1)}})
        rows.append(mark | corrections(tick.lmp_total, latest, previous))
    return pd.DataFrame(rows)


def assess(eligible, phases, output):
    records, event_scores = [], []
    for (delay, clock), model_panel in eligible.groupby(["delay_minutes", "clock"]):
        scopes = {"whole_on_this_clock": model_panel.loc[model_panel.complete],
                  "same_whole_events_both_clocks": model_panel.loc[model_panel.complete_on_both]}
        for name, data in scopes.items():
            if data.empty:
                continue
            test_phases = data.merge(phases, left_on=["event", "issue_at_utc"], right_on=["event_start", "quarter"])
            cohorts = {"all": data, "above_200": data.loc[data.actual.gt(200)],
                       **dict(list(test_phases.groupby("phase")))}
            for cohort, sample in cohorts.items():
                for key in MODELS:
                    records.append({"delay_minutes": delay, "clock": clock, "scope": name, "cohort": cohort,
                                    "model": key, "events": sample.event.nunique(),
                                    "adjusted": int(sample[key].ne(sample.dispatch).sum()),
                                    **score(sample.actual.to_numpy(), sample[key].to_numpy())})
            errors = data[MODELS].sub(data.actual, axis=0).abs()
            per_event = errors.groupby(data.event).mean()
            differences = per_event.sub(per_event.dispatch, axis=0).drop(columns="dispatch")
            event_scores.append(differences.assign(delay_minutes=delay, clock=clock, scope=name))
    pd.DataFrame(records).to_csv(output / "metrics.csv", index=False)
    pd.concat(event_scores).to_csv(output / "per_event_mae_change.csv")


def run(archive, mirror, output):
    output.mkdir(parents=True, exist_ok=True)
    prices = pd.read_parquet(archive).HB_NORTH
    events = event_cohorts(prices)
    phases = events.loc[events.event_start.ge(START) & events.event_start.lt(DEVELOPMENT)]
    data = load(mirror, rejected_path=output / "rejected_report_clocks.csv")
    panels, coverage = [], []
    for event, phase in phases.groupby("event_start"):
        end, = phase.loc[phase.phase.eq("first_sub_200"), "quarter"]
        needed = pd.date_range(event, end, freq=QUARTER)
        event_data = data.loc[data.event.eq(event)]
        for delay in (0, 5):
            for clock in (PUBLISHED, COLLECTED):
                rows = forecasts(event_data, needed, clock, pd.Timedelta(minutes=delay), prices)
                complete = len(rows) == len(needed)
                coverage.append({"event": event, "clock": clock, "delay_minutes": delay, "need": len(needed),
                                 "available": len(rows), "complete": complete,
                                 "paired_vintages": int(rows.outlook_versions.eq(2).sum()) if len(rows) else 0})
                if not rows.empty:
                    panels.append(rows.assign(event=event, clock=clock, delay_minutes=delay, complete=complete))
    eligibility = pd.DataFrame(coverage)
    eligibility["complete_on_both"] = eligibility.groupby(["delay_minutes", "event"]).complete.transform("all")
    eligibility.to_csv(output / "coverage.csv", index=False)
    panel = pd.concat(panels, ignore_index=True).merge(eligibility[["event", "delay_minutes", "clock", "complete_on_both"]],
                                                      on=["event", "delay_minutes", "clock"], validate="many_to_one")
    panel.to_parquet(output / "predictions.parquet", index=False)
    assess(panel, phases, output)


def original_inputs(prices, dispatch_path, settlement_paths, outlook_paths):
    dispatch = pd.read_parquet(dispatch_path).rename(columns={"run": INTERVAL, "published": PUBLISHED,
                                                               "lmp": "lmp_total", "sha256": "batch_sha256"})
    labels = pd.concat([pd.read_csv(path) for path in settlement_paths], ignore_index=True).rename(columns={
        "delivery_start_utc": INTERVAL, "published_at_utc": PUBLISHED, "price": "spp", "sha256": "batch_sha256"})
    labels[[INTERVAL, PUBLISHED]] = labels[[INTERVAL, PUBLISHED]].apply(pd.to_datetime, utc=True)
    first_prices = labels.sort_values(PUBLISHED).drop_duplicates(INTERVAL).set_index(INTERVAL).spp
    # Later November releases extend past the comparison workbook.
    prices = prices.combine_first(first_prices)
    market = pd.concat([dispatch.assign(kind="dispatch", **{COLLECTED: pd.NaT}),
                        labels.assign(kind="settlement"), direct_outlook(outlook_paths).assign(kind="outlook")],
                       ignore_index=True)
    return prices, market


def original_release(prices, dispatch_path, settlement_paths, outlook_paths, output):
    prices, market = original_inputs(prices, dispatch_path, settlement_paths, outlook_paths)
    boundary = pd.Timestamp("2026-11-12T06:00Z")
    issues = pd.date_range(boundary, pd.Timestamp("2026-11-16T06:45Z"), inclusive="left", freq=QUARTER)
    phases = event_cohorts(prices)
    end, = phases.loc[phases.event_start.eq(DEVELOPMENT) & phases.phase.eq("first_sub_200"), "quarter"]
    samples = {"november_development_event": pd.date_range(DEVELOPMENT, end, freq=QUARTER),
               "november_quiet_holdout": issues[issues < boundary+3*pd.Timedelta(days=1)],
               "november_later_holdout": issues[issues >= boundary+3*pd.Timedelta(days=1)]}
    records, metrics = [], []
    for delay in (0, 5):
        for sample, stamps in samples.items():
            frame = forecasts(market, stamps, PUBLISHED, pd.Timedelta(minutes=delay), prices)
            records.append(frame.assign(sample=sample, delay_minutes=delay))
            for model in MODELS:
                metrics.append({"sample": sample, "delay_minutes": delay, "model": model, "requested": len(stamps),
                                "adjusted": int(frame[model].ne(frame.dispatch).sum()),
                                **score(frame.actual.to_numpy(), frame[model].to_numpy())})
    pd.concat(records, ignore_index=True).to_parquet(output / "original_release_predictions.parquet", index=False)
    pd.DataFrame(metrics).to_csv(output / "original_release_metrics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "mirror", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--dispatch", type=Path)
    parser.add_argument("--settlements", nargs="+", type=Path)
    parser.add_argument("--outlooks", nargs="+", type=Path)
    args = parser.parse_args()
    original_arguments = (args.dispatch, args.settlements, args.outlooks)
    if any(original_arguments) and not all(original_arguments):
        parser.error("--dispatch, --settlements and --outlooks are required together")
    run(args.archive, args.mirror, args.output)
    if all(original_arguments):
        original_release(pd.read_parquet(args.archive).HB_NORTH, args.dispatch, args.settlements,
                         args.outlooks, args.output)
