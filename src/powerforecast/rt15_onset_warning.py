"""Test immediate and 30-minute ERCOT spike warnings on a held-out evaluation year."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

from .paper_rt15_historical_hubs import event_cohorts, threshold_at_budget
from .paper_rt15_reserve_tail import complete_events
from .rt15_historical_model_families import CALENDAR, DISPATCH, PRICE_ONLY, calendar
from .rt15_historical_reserves import CALIBRATION, CUTOVER, HOLDOUT
from .rt15_system_basis import fit
from .rt_dispatch import QUARTER, TZ

HORIZONS = {"spike_now": 0, "onset_next_30min": 2, "onset_15_to_30min_ahead": 2}
PHYSICAL = ["online_reserve_mw", "responsive_mw", "online_reserve_change15", "dispatch_headroom",
            "online_adder", "online_adder_change15", "system_change5", "system_change15",
            "preceding_change5", "system_acceleration", *CALENDAR]


def outcomes(index, events, actual):
    starts = pd.DatetimeIndex(events.loc[events.phase.eq("onset"), "quarter"])
    out = pd.DataFrame({"spike_now": actual.reindex(index).gt(200), "onset_now": index.isin(starts)}, index=index)
    early = (index + QUARTER).isin(starts) | (index + 2*QUARTER).isin(starts)
    out["onset_next_30min"] = early | out.onset_now
    out["onset_15_to_30min_ahead"] = early
    return out


def score_models(train, forward, name, columns, root):
    probability = {}
    models = [("logistic", columns, make_pipeline(RobustScaler(), LogisticRegression(max_iter=1000))),
              ("tree", columns, LGBMClassifier(n_estimators=100, num_leaves=7, min_child_samples=48,
                                              n_jobs=1, verbosity=-1, random_state=17))]
    if name == "onset_15_to_30min_ahead":
        models.append(("physical_logistic", PHYSICAL,
                       make_pipeline(RobustScaler(), LogisticRegression(max_iter=1000))))
    for model, features, estimator in models:
        label = f"{name}_{model}"
        estimator.fit(train[features], train[name])
        probability[label] = estimator.predict_proba(forward[features])[:, 1]
        joblib.dump({"estimator": estimator, "features": features, "target": name,
                     "train_last_issue": train.index.max(), "train_label_delay_minutes": 30+15*HORIZONS[name]},
                    root / f"{label}.joblib.gz", compress=3)
    return probability


def warning_leads(alert, onsets):
    leads = pd.DataFrame({"event_start": onsets})
    for minutes in (30, 15, 0):
        limits = onsets - pd.Timedelta(minutes=minutes)
        leads[f"alarm_{minutes}m_before"] = alert.reindex(limits, fill_value=False).to_numpy()
    return leads


def thresholds(scores, test, column, target, availability, mode):
    if mode == "retrospective_30":
        return pd.Series(threshold_at_budget(test[column], test[target], 30), index=test.index)
    if mode == "fixed_2024":
        past = scores.loc[scores.index + availability <= HOLDOUT]
        allowed = int((~past[target]).sum()) // 1000
        return pd.Series(threshold_at_budget(past[column], past[target], allowed), index=test.index)
    days = test.index.tz_convert(TZ).normalize()
    limits = {}
    for day in days.unique():
        cutoff = day.tz_convert("UTC")
        past = scores.loc[(scores.index >= cutoff-pd.Timedelta(days=28)) & (scores.index + availability <= cutoff)]
        allowed = int((~past[target]).sum()) // 1000
        limits[day] = threshold_at_budget(past[column], past[target], allowed)
    return pd.Series(days.map(limits), index=test.index)


def run(cache, output):
    output.mkdir(parents=True, exist_ok=True)
    archive = pd.read_parquet(cache / "north_and_peers.parquet")
    event = event_cohorts(archive.HB_NORTH)
    heldout = event.loc[event.event_start.ge(HOLDOUT)]
    fields = PRICE_ONLY + DISPATCH
    datasets = {delay: calendar(pd.read_parquet(cache / f"inputs_{delay}min.parquet")).dropna(subset=fields+PHYSICAL)
                for delay in (1, 5)}
    common = datasets[1].index.intersection(datasets[5].index)
    metrics, sample_info, ledgers, all_leads = [], [], [], []
    for delay, source in datasets.items():
        data = source.loc[common].join(outcomes(common, event, archive.HB_NORTH))
        data["reference"] = data.last_system + data.old_basis
        directory = output / f"delay_{delay}min"
        directory.mkdir(exist_ok=True)
        for target, quarters in HORIZONS.items():
            available_after = (2 + quarters)*QUARTER
            train = data.loc[data.index + available_after <= CALIBRATION]
            forward = data.loc[(data.index >= CALIBRATION) & (data.index + quarters*QUARTER < CUTOVER)].copy()
            forward["price_tree"] = fit(train, forward, fields, "actual", "reference",
                                        directory / f"{target}_point_tree.joblib.gz")
            classifiers = score_models(train, forward, target, fields, directory)
            forward = forward.assign(**classifiers)
            test = forward.loc[forward.index >= HOLDOUT]
            events = complete_events(heldout, test.index)
            starts = pd.DatetimeIndex(events.loc[events.phase.eq("onset"), "quarter"])
            sample_info.append({"delay_minutes": delay, "target": target, "training_quarters": len(train),
                                "training_positives": int(train[target].sum()), "test_quarters": len(test),
                                "test_positives": int(test[target].sum()), "complete_episodes": len(starts),
                                "train_last_delivery": train.index.max(), "last_test_issue": test.index.max()})
            for column in ("reference", "price_tree", *classifiers):
                for mode in ("fixed_2024", "rolling_28d", "retrospective_30"):
                    threshold = thresholds(forward, test, column, target, available_after, mode)
                    alert = test[column].ge(threshold)
                    leads = warning_leads(alert, starts)
                    metrics.append({"delay_minutes": delay, "target": target, "score": column, "threshold_policy": mode,
                                    "false_alarms": int((alert & ~test[target]).sum()),
                                    "positive_quarters_alerted": int((alert & test[target]).sum()),
                                    "spike_quarters_alerted": int((alert & test.spike_now).sum()),
                                    "episodes_alerted_at_onset": int(leads.alarm_0m_before.sum()),
                                    "episodes_alerted_early": int(leads[["alarm_15m_before", "alarm_30m_before"]].any(axis=1).sum()),
                                    "episodes_alerted_by_onset": int(leads.iloc[:, 1:].any(axis=1).sum()),
                                    "average_precision": average_precision_score(test[target], test[column])})
                    meta = {"delay_minutes": delay, "target": target, "score_model": column, "threshold_policy": mode}
                    all_leads.append(leads.assign(**meta))
                    ledgers.append(pd.DataFrame({"issue_at_utc": test.index, "actual": test.actual.to_numpy(),
                                                 "score": test[column].to_numpy(), "threshold": threshold.to_numpy(),
                                                 "alert": alert.to_numpy(), "label": test[target].to_numpy(), **meta}))
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(sample_info).to_csv(output / "scope.csv", index=False)
    pd.concat(all_leads, ignore_index=True).to_csv(output / "event_alerts.csv", index=False)
    pd.concat(ledgers, ignore_index=True).to_parquet(output / "quarter_alerts.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.cache, args.output)
