"""Evaluate North Hub tail events using older settled prices at four hubs."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor

from .paper_rt15_location_audit import scan_records
from .rt15_data import normalize
from .rt15_experiment import score
from .rt15_geography import HUBS, components
from .rt_dispatch import QUARTER

TWO = 2 * QUARTER
TZ = "America/Chicago"


def hub_archive(folder, years=(2014, 2015), *, partial_year=False):
    full = []
    for year in years:
        file = folder / f"RTMLZHBSPP_{year}.zip"
        series = {}
        for (point, _), values in scan_records(file, HUBS).items():
            if point in series:
                raise ValueError(f"Unexpected multiple series for {point}")
            decoded = normalize((*key, value) for key, value in values.items())
            series[point] = decoded.set_index("delivery_start_utc").price
        if sorted(series) != sorted(HUBS):
            raise ValueError("One or more hubs are unavailable")
        frame = pd.DataFrame(series)
        expected = pd.date_range(pd.Timestamp(f"{year}-01-01", tz=TZ),
                                 pd.Timestamp(f"{year+1}-01-01", tz=TZ), freq=QUARTER,
                                 inclusive="left").tz_convert("UTC")
        if partial_year:
            expected = expected[expected <= frame.index.max()]
        if not frame.index.equals(expected) or frame.isna().any().any():
            raise ValueError(f"Incomplete physical-quarter coverage for {year}")
        full.append(frame)
    return pd.concat(full)


def make_panel(base, archive):
    history = components(archive)
    if not np.allclose(history.north.reindex(base.index), base.actual):
        raise ValueError("North settlement series fails to match the previous replay")
    panel = base.join(history[["peer", "basis"]])
    for lag in (2, 3, 4, 5, 6, 8, 16, 96):
        past = history.reindex(panel.index - lag * QUARTER)
        for label in ("peer", "basis"):
            panel[f"{label}_lag_{lag}"] = past[label].to_numpy()
    if not np.allclose(panel.lag_2, panel.peer_lag_2 + panel.basis_lag_2):
        raise ValueError("Component anchors do not add to the older North settlement")
    panel["hub_range_lag_2"] = archive.max(axis=1).sub(archive.min(axis=1)).reindex(panel.index-TWO).to_numpy()
    core = [name for name in base if name.startswith("lag_")] + ["minute_of_day", "weekday", "month",
                                                              "day_ahead", "day_ahead_gap"]
    geo = [name for name in panel if name.startswith(("peer_lag_", "basis_lag_", "hub_range_lag_"))]
    return panel.dropna(subset=["actual", *core, *geo]), core, geo


def point_forecast(train, test, columns, name, target, anchor, output):
    model = LGBMRegressor(objective="quantile", alpha=.5, n_estimators=110, num_leaves=15,
                          min_child_samples=48, n_jobs=1, verbosity=-1, random_state=17)
    model.fit(train[columns], train[target]-train[anchor])
    joblib.dump({"model": model, "features": columns, "anchor": anchor,
                 "last_train_delivery": str(train.index.max())}, output / f"{name}.joblib.gz", compress=3)
    return test[anchor] + model.predict(test[columns])


def threshold_at_budget(values, high, budget=10):
    false_scores = np.sort(np.asarray(values)[~np.asarray(high)])[::-1]
    if len(false_scores) <= budget:
        raise ValueError("Insufficient negative examples to calibrate alarm budget")
    return float(np.nextafter(false_scores[budget], np.inf))


def alert_models(panel, core, geo, test, output):
    cutoff = pd.Timestamp("2014-10-01", tz=TZ)
    boundary = pd.Timestamp("2015-01-01", tz=TZ)
    train = panel.loc[panel.index+TWO <= cutoff]
    tune = panel.loc[(panel.index >= cutoff) & (panel.index+TWO <= boundary)]
    scores = {"older_price": (tune.lag_2, test.lag_2)}
    for name, features in [("price_classifier", core), ("geographic_classifier", core+geo)]:
        model = LGBMClassifier(n_estimators=90, num_leaves=15, min_child_samples=40, n_jobs=1,
                               verbosity=-1, random_state=17)
        model.fit(train[features], train.actual.gt(200))
        scores[name] = (model.predict_proba(tune[features])[:, 1], model.predict_proba(test[features])[:, 1])
        joblib.dump({"model": model, "features": features, "last_train_delivery": str(train.index.max())},
                    output / f"{name}.joblib.gz", compress=3)
    thresholds, alerts = [], {}
    for name, (basis, forward) in scores.items():
        threshold = threshold_at_budget(basis, tune.actual.gt(200))
        alerts[name] = np.asarray(forward) >= threshold
        thresholds.append({"model": name, "threshold": threshold, "validation_n": len(tune),
                           "validation_false_alerts": int(((basis >= threshold) & tune.actual.le(200)).sum())})
    return pd.DataFrame(alerts, index=test.index), pd.DataFrame(thresholds)


def event_cohorts(prices):
    spikes = prices.loc[prices.gt(200)]
    interval = spikes.index.to_series().diff()
    groups = spikes.groupby(interval.gt(pd.Timedelta(hours=1)).cumsum())
    phases = []
    for _, group in groups:
        first, peak, last = group.index[0], group.idxmax(), group.index[-1]
        points = {"onset": first, "peak": peak, "first_sub_200": last + QUARTER}
        for name, stamp in points.items():
            if stamp in prices.index:
                phases.append({"event_start": first, "phase": name, "quarter": stamp,
                               "event_peak": float(group.max()), "event_spike_quarters": len(group)})
    return pd.DataFrame(phases)


def paired_phase_audit(events, output):
    reversal = events.loc[events.phase.eq("first_sub_200")].copy()
    reversal["operating_day"] = reversal.event_start.dt.tz_convert(TZ).dt.date
    errors = reversal[["north_only", "geography_direct", "geography_split"]].sub(reversal.actual, axis=0).abs()
    paired = pd.DataFrame({"operating_day": reversal.operating_day, "rows": 1})
    names = ["geography_direct", "geography_split"]
    for name in names:
        paired[name] = errors[name] - errors.north_only
    groups = paired.groupby("operating_day").sum()
    random = np.random.default_rng(17)
    offsets = random.integers(0, len(groups), size=(10000, len(groups)))
    sizes = groups.rows.to_numpy()[offsets].sum(axis=1)
    results = []
    for name in names:
        sampled = groups[name].to_numpy()[offsets].sum(axis=1) / sizes
        low, high = np.quantile(sampled, [.025, .975])
        results.append({"model": name, "comparison": "north_only", "events": len(reversal),
                        "operating_dates": len(groups), "mae_difference": paired[name].mean(),
                        "improved_events": int(paired[name].lt(0).sum()),
                        "bootstrap_low": low, "bootstrap_high": high})
    pd.DataFrame(results).to_csv(output / "paired_reversal_audit.csv", index=False)

    components = events.reset_index().pivot(index="event_start", columns="phase", values=["actual", "peer", "basis"])
    moves = components.xs("first_sub_200", axis=1, level=1) - components.xs("peak", axis=1, level=1)
    moves["larger_local_component"] = moves.basis.abs() > moves.peer.abs()
    moves.to_csv(output / "event_movement_attribution.csv")



def evaluate(panel, core, geo, output):
    cutoff = pd.Timestamp("2015-01-01", tz=TZ)
    train = panel.loc[panel.index + TWO <= cutoff]
    test = panel.loc[panel.index >= cutoff].copy()
    models = output / "models"
    models.mkdir(exist_ok=True)
    predictions = {"older_settlement": test.lag_2,
                   "north_only": point_forecast(train, test, core, "north_only", "actual", "lag_2", models),
                   "geography_direct": point_forecast(train, test, core+geo, "geography_direct",
                                                      "actual", "lag_2", models)}
    peer = point_forecast(train, test, core+geo, "peer", "peer", "peer_lag_2", models)
    basis = point_forecast(train, test, core+geo, "basis", "basis", "basis_lag_2", models)
    predictions["geography_split"] = peer + basis
    test = test.assign(**predictions, predicted_peer=peer, predicted_north_basis=basis)
    phases = event_cohorts(test.actual).set_index("quarter")
    figures = []
    scoring = {"all_quarters": test, "spike_quarters": test.loc[test.actual.gt(200)]}
    scoring.update({label: test.loc[block.index] for label, block in phases.groupby("phase")})
    for sample, rows in scoring.items():
        for name in predictions:
            figures.append({"sample": sample, "model": name,
                            **score(rows.actual.to_numpy(), rows[name].to_numpy())})
    pd.DataFrame(figures).to_csv(output / "price_metrics.csv", index=False)
    cols = ["actual", "peer", "basis", "predicted_peer", "predicted_north_basis", *predictions]
    test[cols].to_parquet(output / "predictions.parquet")
    events = phases.join(test[cols]).rename_axis("quarter")
    events.to_csv(output / "event_phases.csv")
    paired_phase_audit(events, output)
    alerts, thresholds = alert_models(panel, core, geo, test, models)
    outcomes = test.actual.gt(200)
    onset = phases.loc[phases.phase.eq("onset")].index
    results = [{"model": name, "test_quarters": len(test), "spike_quarters": int(outcomes.sum()),
                "spikes_alerted": int((trigger & outcomes).sum()),
                "false_alerts": int((trigger & ~outcomes).sum()), "events": len(onset),
                "onsets_alerted": int(trigger.loc[onset].sum())}
               for name, trigger in alerts.items()]
    thresholds.merge(pd.DataFrame(results), on="model", validate="one_to_one").to_csv(
        output / "alert_metrics.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for item in ("prices", "base", "output"):
        p.add_argument("--" + item, type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    archive = hub_archive(a.prices)
    panel, core, geo = make_panel(pd.read_parquet(a.base), archive)
    archive.to_parquet(a.output / "historic_four_hub_prices.parquet")
    evaluate(panel, core, geo, a.output)
