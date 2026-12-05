"""Test 15- and 30-minute warnings for the start of North Hub price spikes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .paper_rt15_historical_hubs import event_cohorts
from .rt15_forward_archive import DEVELOPMENT, START
from .rt15_forward_holdout import COLLECTED, INTERVAL, PUBLISHED, RUN, load, outlook_runs
from .rt15_geography import NORTH
from .rt15_revision_magnitude import original_inputs
from .rt_dispatch import QUARTER, TZ

POLICIES = ["persistence", "outlook", "outlook_before_spike", "two_reports_before_spike",
            "rising_dispatch_before_spike"]


def signals(raw, issues, clock, delay, prices, starts):
    kinds = dict(list(raw.groupby("kind")))
    if "dispatch" not in kinds:
        return []
    dispatch = kinds["dispatch"].sort_values([INTERVAL, PUBLISHED, COLLECTED])
    outlook = kinds.get("outlook")
    rows = []
    for issue in issues:
        available_time = issue - delay
        prior = dispatch.loc[dispatch[clock].le(available_time) & dispatch[INTERVAL].between(issue-QUARTER, available_time)
                             & dispatch[INTERVAL].le(dispatch[PUBLISHED])]
        if prior.empty:
            continue
        latest = prior.iloc[-1]
        older_runs = prior.drop_duplicates(INTERVAL, keep="last")
        observed_move = latest.lmp_total - older_runs.iloc[0].lmp_total
        visible = outlook.loc[outlook[clock].le(available_time)] if outlook is not None else None
        for steps in (1, 2):
            delivery = issue + steps*QUARTER
            if delivery not in prices.index:
                continue
            versions = [] if visible is None else outlook_runs(visible, issue, clock, [NORTH], target_start=delivery)
            estimates = [version[3][NORTH].mean() for version in versions]
            eligible = latest.lmp_total < 200
            row = {"issue": issue, "delivery": delivery, "lead_minutes": steps*15,
                   "arrival_clock": clock, "buffer_minutes": int(delay.total_seconds()/60),
                   "onset": delivery in starts, "known_price": latest.lmp_total,
                   "dispatch_run": latest[INTERVAL], "dispatch_available": latest[clock],
                   "dispatch_sha256": latest.batch_sha256, "versions": len(versions),
                   "observed_dispatch_move": observed_move,
                   "oldest_dispatch_available": older_runs.iloc[0][clock],
                   "oldest_dispatch_sha256": older_runs.iloc[0].batch_sha256,
                   "persistence": latest.lmp_total >= 200,
                   "outlook": bool(estimates and estimates[-1] >= 200),
                   "outlook_before_spike": bool(eligible and estimates and estimates[-1] >= 200),
                   "rising_dispatch_before_spike": bool(eligible and observed_move > 0 and estimates and estimates[-1] >= 200),
                   "two_reports_before_spike": bool(eligible and len(estimates) == 2 and min(estimates) >= 200)}
            for label, version in zip(("latest", "previous"), reversed(versions)):
                run, published, collected, values, inputs = version
                row.update({f"{label}_run": run, f"{label}_published": published, f"{label}_collected": collected,
                            f"{label}_price": values[NORTH].mean(),
                            f"{label}_source": "|".join(sorted(inputs.batch_sha256.unique()))})
            rows.append(row)
    return rows


def historical(raw, prices, phases):
    starts = pd.DatetimeIndex(phases.loc[phases.phase.eq("onset"), "quarter"])
    holdout = phases.loc[phases.event_start.ge(START) & phases.event_start.lt(DEVELOPMENT)]
    historical_rows = []
    dispatch = raw.loc[raw.kind.eq("dispatch")].sort_values(COLLECTED)
    forecasts = raw.loc[raw.kind.eq("outlook")].sort_values(COLLECTED)
    for table, keys, column in ((dispatch, [INTERVAL, PUBLISHED, "node"], "lmp_total"),
                                (forecasts, [RUN, INTERVAL, PUBLISHED, "node"], "lmp")):
        if table.groupby(keys)[column].nunique().gt(1).any():
            raise ValueError("Overlapping cache has conflicting archived prices")
    dispatch = dispatch.drop_duplicates([INTERVAL, PUBLISHED, "node"])
    forecasts = forecasts.drop_duplicates([RUN, INTERVAL, PUBLISHED, "node"])
    for event, group in holdout.groupby("event_start"):
        reversal, = group.loc[group.phase.eq("first_sub_200"), "quarter"]
        first = event-3*QUARTER
        inputs = pd.concat([dispatch.loc[dispatch[INTERVAL].between(first, reversal)],
                            forecasts.loc[forecasts[RUN].between(first, reversal)]])
        issues = pd.date_range(event-2*QUARTER, reversal-QUARTER, freq=QUARTER)
        for minutes in (0, 5):
            for clock in (PUBLISHED, COLLECTED):
                rows = signals(inputs, issues, clock, pd.Timedelta(minutes=minutes), prices, starts)
                historical_rows.extend(dict(row, window="event_context", event=event) for row in rows)
    panel = pd.DataFrame(historical_rows)
    key = ["event", "issue", "delivery", "buffer_minutes"]
    return panel.loc[panel.groupby(key).arrival_clock.transform("nunique").eq(2)]


def ordinary(raw, prices, phases):
    dates = pd.date_range("2026-11-12", "2026-11-15", freq="D", tz=TZ)
    starts = pd.DatetimeIndex(phases.loc[phases.phase.eq("onset"), "quarter"])
    ordinary_rows = []
    for day in dates:
        origin = (day + pd.Timedelta(hours=18)).tz_convert("UTC")
        issues = pd.date_range(origin, periods=18, freq=QUARTER)
        for minutes in (0, 5):
            rows = signals(raw, issues, PUBLISHED, pd.Timedelta(minutes=minutes), prices, starts)
            ordinary_rows.extend(dict(row, window="scheduled_november_evenings", event=pd.NaT) for row in rows)
    return pd.DataFrame(ordinary_rows)


def evaluate(panel):
    metrics, episodes = [], []
    for (window, delay, clock), data in panel.groupby(["window", "buffer_minutes", "arrival_clock"]):
        active = data.loc[data.onset & data.delivery.eq(data.event)]
        full = active.groupby("event").lead_minutes.nunique().loc[lambda count: count.eq(2)].index
        per_event = active.loc[active.event.isin(full)].groupby("event")[POLICIES].any()
        episodes.append(per_event.assign(window=window, delay=delay, clock=clock))
        for lead, sample in data.groupby("lead_minutes"):
            for policy in POLICIES:
                metrics.append({"window": window, "delay": delay, "clock": clock, "lead_minutes": lead,
                                "model": policy, "n": len(sample), "forecast_available": sample.versions.gt(0).sum(),
                                "positives": sample.onset.sum(), "true_alerts": (sample[policy] & sample.onset).sum(),
                                "false_alerts": (sample[policy] & ~sample.onset).sum(),
                                "events_with_both_leads": len(full), "events_warned": per_event[policy].sum()})
    return pd.DataFrame(metrics), pd.concat(episodes)


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    prices = pd.read_parquet(args.archive).HB_NORTH
    mirror = load(args.mirror, rejected_path=args.output / "clock_conflicts.csv")
    if args.supplement:
        mirror = pd.concat([mirror, load(args.supplement,
                                         rejected_path=args.output / "supplement_clock_conflicts.csv")], ignore_index=True)
    direct_prices, direct = original_inputs(prices, args.dispatch, args.settlements, args.outlooks)
    replay = historical(mirror, prices, event_cohorts(prices))
    scheduled = ordinary(direct, direct_prices, event_cohorts(direct_prices))
    data = pd.concat([replay, scheduled], ignore_index=True)
    metrics, episodes = evaluate(data)
    data.to_parquet(args.output / "warnings.parquet", index=False)
    metrics.to_csv(args.output / "metrics.csv", index=False)
    episodes.to_csv(args.output / "both_leads_event_alerts.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "mirror", "dispatch", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    for arg in ("settlements", "outlooks"):
        parser.add_argument("--"+arg, type=Path, nargs="+", required=True)
    parser.add_argument("--supplement", type=Path)
    run(parser.parse_args())
