"""Calibrate separate spike and onset alerts on earlier 2026 quarters."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

from .paper_rt15 import price_design
from .paper_rt15_exogenous import day_ahead
from .paper_rt15_historical_hubs import event_cohorts, make_panel, threshold_at_budget
from .rt15_system_archive import PRICE, PHYSICAL
from .rt15_system_basis import CUTOFF, design, fit
from .rt_dispatch import QUARTER, TZ

TRAIN_END = pd.Timestamp("2026-05-01", tz=TZ).tz_convert("UTC")
BUDGETS = (1, 3, 5)


def estimate(train, forward, point_fields, model_root):
    outputs = {"older_settlement": forward.lag_2,
               "system_plus_older_basis": forward.last_system_price+forward.older_north_basis}
    system = fit(train, forward, point_fields, "target_system", "last_system_price",
                 model_root / "point_system.joblib.gz")
    basis = fit(train, forward, point_fields, "target_basis", "older_north_basis",
                model_root / "point_basis.joblib.gz")
    outputs["two_part_price"] = system+basis
    features = [
        "lag_2", "lag_3", "day_ahead", "peer_lag_2", "basis_lag_2", "hub_range_lag_2",
        "system_lambda", "system_lambda_change", "system_gap", "energy_adder", "adder_change",
        "supply_limit_mw", "supply_limit_change_mw", "last_system_price", "older_north_basis",
        "minute_of_day", "weekday",
    ]
    tree_options = dict(n_estimators=80, num_leaves=7, min_child_samples=24, n_jobs=1,
                        verbosity=-1, random_state=17)
    for name, target, model in (
        ("spike_tree", "is_spike", LGBMClassifier(**tree_options)),
        ("onset_tree", "is_onset", LGBMClassifier(**tree_options)),
        ("spike_logit", "is_spike", make_pipeline(RobustScaler(), LogisticRegression(max_iter=1000))),
        ("onset_logit", "is_onset", make_pipeline(RobustScaler(), LogisticRegression(max_iter=1000))),
    ):
        model.fit(train[features], train[target])
        outputs[name] = model.predict_proba(forward[features])[:, 1]
        joblib.dump({"estimator": model, "features": features, "prediction_target": target,
                     "training_last_delivery": str(train.index.max())}, model_root / f"{name}.joblib.gz",
                    compress=3)
    outputs["spike_tree_plus_onset"] = outputs["spike_tree"] + .25 * outputs["onset_tree"]
    return forward[["actual", "is_spike", "is_onset", "system_run"]].assign(**outputs), list(outputs)


def calibrated_alerts(validation, test, names, delay):
    lines, predictions = [], []
    order = test.index
    before = pd.Series(False, index=order)
    for offset in (1, 2):
        before |= test.is_onset.reindex(order+offset*QUARTER, fill_value=False).set_axis(order)
    negative_count = int((~validation.is_spike).sum())
    for budget in BUDGETS:
        allowed = negative_count*budget//1000
        for name in names:
            threshold = threshold_at_budget(validation[name], validation.is_spike, allowed)
            validation_trigger = validation[name].ge(threshold)
            alert = test[name].ge(threshold)
            lines.append({
                "lag_assumption_minutes": delay, "budget_per_1000_validation_negatives": budget,
                "model": name, "score_threshold": threshold, "validation_n": len(validation),
                "validation_false_alarms": int((validation_trigger & ~validation.is_spike).sum()),
                "test_n": len(test), "test_spikes": int(test.is_spike.sum()),
                "test_onsets": int(test.is_onset.sum()), "test_false_alarms": int((alert & ~test.is_spike).sum()),
                "test_spikes_caught": int((alert & test.is_spike).sum()),
                "test_onsets_caught": int((alert & test.is_onset).sum()),
                "test_alerts_in_two_quarters_preceding_onsets": int((alert & before).sum()),
                "test_spike_average_precision": average_precision_score(test.is_spike, test[name]),
                "test_onset_average_precision": average_precision_score(test.is_onset, test[name]),
            })
            predictions.append(pd.DataFrame({"issue_at_utc": order, "actual": test.actual, "spike": test.is_spike,
                                             "onset": test.is_onset, "model": name, "budget": budget,
                                             "score": test[name], "alert": alert}))
    return lines, pd.concat(predictions, ignore_index=True)


def rolling_alerts(history, test, names, delay):
    daily, summaries, diagnostics = [], [], []
    with_threshold = test.copy()
    dates = test.index.tz_convert(TZ).normalize()
    for day in dates.unique():
        cutoff = day.tz_convert("UTC")
        prior = history.loc[(history.index >= cutoff-pd.Timedelta(days=28))
                            & (history.index+2*QUARTER <= cutoff)]
        negative_count = int((~prior.is_spike).sum())
        for budget in BUDGETS:
            for name in names:
                allowed = negative_count*budget//1000
                limit = threshold_at_budget(prior[name], prior.is_spike, allowed)
                with_threshold.loc[dates == day, f"{name}_{budget}"] = limit
                daily.append({"assumed_delay_minutes": delay, "date": day, "model": name,
                              "target_per_1000": budget, "threshold": limit,
                              "last_allowed_delivery": prior.index.max(), "prior_negatives": negative_count})
    for name in names:
        for budget in BUDGETS:
            alert = test[name].ge(with_threshold[f"{name}_{budget}"])
            summaries.append({"assumed_delay_minutes": delay, "model": name, "target_per_1000": budget,
                              "test_n": len(test), "spikes_caught": int((alert & test.is_spike).sum()),
                              "onsets_caught": int((alert & test.is_onset).sum()),
                              "false_alarms": int((alert & ~test.is_spike).sum())})
        # These operating points use actual test negatives only to characterize
        # ranking. The cutoffs are never used in past or future forecasts.
        for count in (10, 20, 30):
            limit = threshold_at_budget(test[name], test.is_spike, count)
            selected = test[name].ge(limit)
            diagnostics.append({"assumed_delay_minutes": delay, "model": name, "requested_false_alerts": count,
                                "realized_false_alerts": int((selected & ~test.is_spike).sum()),
                                "spikes_caught": int((selected & test.is_spike).sum()),
                                "onsets_caught": int((selected & test.is_onset).sum())})
    return daily, summaries, diagnostics


def run(reports, hubs, system_prices, da, output):
    output.mkdir(parents=True, exist_ok=True)
    regional = pd.read_parquet(hubs)
    north = regional.HB_NORTH.rename("price").rename_axis("delivery_start_utc").reset_index()
    base = price_design(north, 2)
    base["day_ahead"] = day_ahead(da).reindex(base.index.floor("h")).to_numpy()
    base["day_ahead_gap"] = base.day_ahead-base.lag_2
    base, core, geo = make_panel(base, regional)
    system = pd.read_parquet(system_prices).realized_system_component
    history = pd.read_parquet(reports)
    event_windows = event_cohorts(regional.HB_NORTH)
    onsets = event_windows.loc[event_windows.phase.eq("onset"), "quarter"]
    fields = core + geo + PRICE + PHYSICAL + ["last_system_price", "older_system_price", "older_north_basis"]
    scores, samples, daily_cutoffs, rolling, diagnostics = [], [], [], [], []
    for delay in (1, 5):
        frame = design(base, history, system, delay).dropna(subset=fields+["target_system", "target_basis"])
        frame = frame.assign(is_spike=frame.actual.gt(200), is_onset=frame.index.isin(onsets))
        train = frame.loc[frame.index+2*QUARTER <= TRAIN_END]
        prospective = frame.loc[frame.index >= TRAIN_END]
        models = output / f"lag{delay}_models"
        models.mkdir(exist_ok=True)
        forecasts, names = estimate(train, prospective, fields, models)
        validation = forecasts.loc[forecasts.index+2*QUARTER <= CUTOFF]
        test = forecasts.loc[forecasts.index >= CUTOFF]
        lines, alerts = calibrated_alerts(validation, test, names, delay)
        scores.extend(lines)
        thresholds, metrics, ranks = rolling_alerts(forecasts, test, names, delay)
        daily_cutoffs.extend(thresholds)
        rolling.extend(metrics)
        diagnostics.extend(ranks)
        alerts.to_parquet(output / f"lag{delay}_alerts.parquet", index=False)
        forecasts.to_parquet(output / f"lag{delay}_scores.parquet")
        samples.append({"delay": delay, "train_n": len(train), "train_spikes": int(train.is_spike.sum()),
                        "train_onsets": int(train.is_onset.sum()), "calibration_n": len(validation),
                        "calibration_spikes": int(validation.is_spike.sum()),
                        "calibration_onsets": int(validation.is_onset.sum()), "test_n": len(test),
                        "last_training_delivery": train.index.max(), "last_calibration_delivery": validation.index.max()})
    pd.DataFrame(scores).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(samples).to_csv(output / "sample.csv", index=False)
    pd.DataFrame(daily_cutoffs).to_csv(output / "rolling_thresholds.csv", index=False)
    pd.DataFrame(rolling).to_csv(output / "rolling_alert_metrics.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(output / "matched_false_alarm_diagnostic.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reports", "hubs", "system-prices", "day-ahead", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.reports, args.hubs, args.system_prices, args.day_ahead, args.output)
