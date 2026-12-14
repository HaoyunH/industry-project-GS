"""Test exact-quarter and early ERCOT warnings across scheduled evening windows."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .paper_rt15_historical_hubs import event_cohorts, threshold_at_budget
from .paper_rt15_reserve_tail import complete_events
from .rt15_experiment import score
from .rt15_forward_holdout import COLLECTED, INTERVAL, PUBLISHED, load, outlook_runs, visible
from .rt15_geography import NORTH
from .rt15_onset_warning import warning_leads
from .rt_dispatch import QUARTER, TZ

SPLIT = pd.Timestamp("2026-09-16", tz=TZ).tz_convert("UTC")
TARGETS = {"spike_now": ["dispatch", "system_price", "rtd_this", "capped_blend"],
           "onset_15_to_30min_ahead": ["dispatch", "system_price", "rtd_this", "rtd_next_two_max",
                                      "rtd_forward_rise"]}


def panel_for_clock(data, market, starts, clock, requested):
    rows = []
    coverage = []
    groups = dict(list(data.groupby("event", sort=True)))
    for evening, issues in requested.items():
        group = groups.get(evening, data.iloc[:0])
        feeds = dict(list(group.groupby("kind")))
        if len(feeds) != 4:
            coverage.append({"evening": evening, "clock": clock, "eligible": 0, "requested": len(issues)})
            continue
        labels = feeds["settlement"].sort_values(PUBLISHED).drop_duplicates(INTERVAL).set_index(INTERVAL)
        if (not labels[PUBLISHED].ge(labels.index + QUARTER).all()
                or not np.allclose(labels.spp, market.reindex(labels.index), rtol=0, atol=.00001)):
            raise ValueError(f"Mirrored settlement differs from official price or timing on {evening}")
        count = 0
        for issue in issues:
            times = pd.date_range(issue, periods=3, freq=QUARTER)
            actual = labels.reindex(times)
            if actual.spp.isna().any():
                continue
            outlook = outlook_runs(feeds["outlook"], issue, clock, [NORTH], quarters=3)
            dispatch = visible(feeds["dispatch"], issue, clock)
            dispatch = dispatch.loc[dispatch[INTERVAL].between(issue-QUARTER, issue)
                                    & dispatch[INTERVAL].le(dispatch[PUBLISHED])].sort_values([INTERVAL, PUBLISHED])
            adders = visible(feeds["adders"], issue, clock)
            adders = adders.loc[adders[INTERVAL].between(issue-QUARTER, issue)
                                & adders[INTERVAL].le(adders[PUBLISHED])].sort_values([INTERVAL, PUBLISHED])
            if not outlook or dispatch.empty or adders.empty:
                continue
            run, posted, received, next_prices, _ = outlook[-1]
            quotes = next_prices[NORTH].to_numpy().reshape(3, 3).mean(axis=1)
            tick, system = dispatch.iloc[-1], adders.iloc[-1]
            anchor = tick.lmp_total
            future_peak = max(quotes[1:])
            rows.append({"issue": issue, "evening": evening, "actual": actual.spp.iloc[0],
                         "labels_available_at": actual[PUBLISHED].max(),
                         "spike_now": actual.spp.iloc[0] > 200,
                         "onset_15_to_30min_ahead": times[1:].isin(starts).any(), "dispatch": anchor,
                         "dispatch_run": tick[INTERVAL], "dispatch_available": tick[clock],
                         "system_price": system.system_lambda+system.rtrdpa,
                         "system_available": system[clock], "rtd_run": run, "rtd_posted": posted,
                         "rtd_received": received, "rtd_this": quotes[0],
                         "rtd_15m": quotes[1], "rtd_30m": quotes[2], "rtd_next_two_max": future_peak,
                         "rtd_forward_rise": future_peak-max(quotes[0], anchor),
                         "capped_blend": anchor + np.clip(.25*(quotes[0]-anchor), -50, 50)})
            count += 1
        coverage.append({"evening": evening, "clock": clock, "eligible": count, "requested": len(issues)})
    panel = (pd.DataFrame(rows).sort_values("evening").drop_duplicates("issue").set_index("issue").sort_index())
    return panel, coverage


def alerts(calibration, test, onsets, clock, event_sample):
    metrics, points, timing = [], [], []
    for target, candidates in TARGETS.items():
        high = test[target]
        past = calibration[target]
        if not high.any():
            raise ValueError(f"No holdout positives for {target}")
        budgets = ((0, 1, 2, 3) if event_sample else (.01, .02, .05))
        for budget in budgets:
            hindsight_budget = budget if event_sample else int((~high).sum()*budget)
            calibration_budget = int((~past).sum()*budget) if not event_sample else 0
            for model in candidates:
                thresholds = {"matched_holdout_rank": threshold_at_budget(test[model], high, hindsight_budget)}
                if not event_sample:
                    thresholds["frozen_calibration"] = threshold_at_budget(calibration[model], past, calibration_budget)
                for policy, threshold in thresholds.items():
                    alert = test[model].ge(threshold)
                    leads = warning_leads(alert, onsets)
                    meta = {"clock": clock, "target": target, "model": model, "policy": policy,
                            "target_false_alarm_budget": budget, "budget_unit": "quarters" if event_sample else "fraction"}
                    timing.append(leads.assign(**meta))
                    points.append(pd.DataFrame({"score": test[model], "threshold": threshold,
                                                "label": high, "alert": alert, **meta}))
                    metrics.append(dict(meta, threshold=threshold, n=len(test),
                                        positives=int(high.sum()), false_alarms=int((alert & ~high).sum()),
                                        true_alarms=int((alert & high).sum()),
                                        average_precision=average_precision_score(high, test[model]),
                                        complete_episodes=len(onsets),
                                        episodes_alerted_at_onset=int(leads.alarm_0m_before.sum()),
                                        episodes_alerted_early=int(
                                            leads[["alarm_15m_before", "alarm_30m_before"]].any(axis=1).sum())))
    return metrics, points, timing


def run(hubs, source, output, event_windows=False):
    output.mkdir(parents=True, exist_ok=True)
    north = pd.read_parquet(hubs).HB_NORTH
    phases = event_cohorts(north)
    starts = pd.DatetimeIndex(phases.loc[phases.phase.eq("onset"), "quarter"])
    data = load(source)
    requested = {}
    manifest = pd.read_csv(source / "source_manifest.csv", parse_dates=["event", "start", "end"])
    for item in manifest.drop_duplicates("event").itertuples(index=False):
        if event_windows:
            if item.development:
                continue
            requested[item.event] = pd.date_range(item.start+QUARTER, item.end-3*QUARTER, freq=QUARTER)
        else:
            requested[item.event] = pd.date_range(item.event, periods=18, freq=QUARTER)
    frames, coverage = {}, []
    for clock in (PUBLISHED, COLLECTED):
        frames[clock], seen = panel_for_clock(data, north, starts, clock, requested)
        coverage.extend(seen)
    common = frames[PUBLISHED].index.intersection(frames[COLLECTED].index)
    metrics, point_scores, points, timing, scope = [], [], [], [], []
    for clock, frame in frames.items():
        frame = frame.loc[common]
        frame.to_parquet(output / f"{clock}_panel.parquet")
        calibration = frame.loc[(frame.index < SPLIT) & frame.labels_available_at.le(SPLIT)]
        test = frame.loc[frame.index >= SPLIT]
        whole = complete_events(phases.loc[phases.event_start.ge(SPLIT)], test.index)
        onsets = pd.DatetimeIndex(whole.loc[whole.phase.eq("onset"), "quarter"])
        # Require coverage of both early warning opportunities for event-level comparisons.
        lead_15 = (onsets-QUARTER).isin(test.index)
        both_leads = lead_15 & (onsets-2*QUARTER).isin(test.index)
        warning_events = onsets[lead_15 if event_windows else both_leads]
        scope.append({"clock": clock, "calibration_n": len(calibration), "test_n": len(test),
                      "last_calibration_label_at": calibration.labels_available_at.max(),
                      "first_test_issue": test.index.min(), "last_test_issue": test.index.max(),
                      "complete_events_with_scored_leads": len(warning_events),
                      "complete_events_with_both_leads": int(both_leads.sum()), "whole_events": len(onsets)})
        new_metrics, new_points, new_timing = alerts(calibration, test, warning_events, clock, event_windows)
        metrics.extend(new_metrics)
        points.extend(new_points)
        timing.extend(new_timing)
        for name in ("dispatch", "rtd_this", "capped_blend"):
            point_scores.append({"clock": clock, "model": name,
                                 **score(test.actual.to_numpy(), test[name].to_numpy())})
    for name, rows in (("metrics", metrics), ("coverage", coverage), ("scope", scope), ("price_scores", point_scores)):
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False)
    pd.concat(points).to_parquet(output / "alert_decisions.parquet")
    pd.concat(timing, ignore_index=True).to_csv(output / "event_alerts.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hubs", "source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--event-windows", action="store_true")
    run(**vars(parser.parse_args()))
