"""Matched hourly median, storage, and spike experiments at prior-day 09 Central."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .battery_experiment import metrics
from .capacity_buffer import BUFFER_FEATURES, attach_capacity
from .hourly_price_challengers import archive_series, lookup, market_features, physical_features, recent_shape
from .price_models import neural
from .price_regimes import inputs
from .rt15_experiment import save_lightgbm
from .storage import STORAGE_FEATURES, attach_battery_power, attach_dispatch, battery_ledger


def seasonal(archive, frame, prior_year, weeks=None):
    """Compare a previously archived profile and a rolling same-weekday profile."""
    delivery = pd.DatetimeIndex(frame.delivery_start_utc)
    issue = pd.DatetimeIndex(frame.issue_at_utc)
    if weeks is not None:
        # Move calendar weeks in Central time so Monday 19 stays Monday 19 after DST.
        local = delivery.tz_convert("America/Chicago")
        options = []
        for week in range(1, weeks + 1):
            shifted = (local.tz_localize(None) - pd.Timedelta(weeks=week)).tz_localize(
                "America/Chicago", ambiguous="NaT", nonexistent="NaT")
            shifted = shifted.tz_convert("UTC")
            available = shifted.notna() & (shifted + pd.Timedelta(hours=2) <= issue)
            options.append(np.where(available, lookup(archive, shifted), np.nan))
        return np.nanmedian(np.stack(options), axis=0)
    reference = archive[archive.index.tz_convert("America/Chicago").year < prior_year]
    local = reference.index.tz_convert("America/Chicago")
    profile = reference.groupby([local.dayofweek, local.hour]).median()
    day = delivery.tz_convert("America/Chicago")
    return profile.reindex(list(zip(day.dayofweek, day.hour))).to_numpy()


def matched_alert_count(y, risk, budget):
    """Retrospective ranking comparison, with stable time order for tied scores."""
    order = np.argsort(-np.asarray(risk), kind="stable")
    events = np.asarray(y)[order] > 200
    eligible = np.cumsum(~events) <= budget
    return int(np.sum(events & eligible))


def run(cache, previous, output):
    output.mkdir(parents=True, exist_ok=True)
    base, replay = inputs()
    rt, da = archive_series(cache)
    replay["rt_price_usd_mwh"] = lookup(rt, pd.DatetimeIndex(replay.delivery_start_utc))
    frame = pd.concat([base, replay], ignore_index=True).sort_values("delivery_start_utc")
    supply = attach_capacity(frame)
    valid = pd.to_datetime(supply.capacity_available_at_utc, utc=True) <= supply.issue_at_utc
    headroom = supply[BUFFER_FEATURES].where(valid)
    storage = attach_battery_power(supply.copy(), battery_ledger())
    storage = attach_dispatch(storage, 2)
    published = pd.read_parquet(previous / "hourly/predictions.parquet")
    spread = pd.read_parquet(previous / "spread/predictions.parquet")
    controls = pd.concat([published, spread], ignore_index=True)
    reports, rows = [], []
    for target, series, label in [("RT", rt, "rt_price_usd_mwh"), ("DA", da, "da_actual")]:
        recent = seasonal(series, frame, 2024, 6)
        physical = physical_features(frame, target)
        market = pd.concat([market_features(frame, rt, da), recent_shape(frame, rt, da)], axis=1)
        weather = [c for c in physical if c.startswith(("temperature", "forecast_", "netload_"))]
        simple = pd.concat([physical[weather], headroom], axis=1)
        all_x = pd.concat([physical, market, headroom], axis=1)
        for year in [2024, 2025, 2026]:
            test = frame.year.eq(year)
            train = frame.year.lt(year)
            y = frame.loc[train, label]
            actual = frame.loc[test, label].to_numpy()
            ids = frame.loc[test, ["delivery_start_utc", "issue_at_utc"]]
            full = seasonal(series, frame.loc[test], year)
            anchor = pd.Series(recent, index=frame.index)
            fallback = float(y.median())
            anchor = anchor.fillna(fallback)
            points = {"full_history_weekday_hour": full, "six_week_weekday_hour": anchor.loc[test].to_numpy()}
            groups = {name: "all_hours" for name in points}
            risk = {}
            folder = output / f"{target}_{year}"
            folder.mkdir(exist_ok=True)
            for feature_set, name in [(simple, "median_plus_ridge"), (all_x, "median_plus_lightgbm")]:
                xt = feature_set.loc[train]
                xv = feature_set.loc[test]
                truth = y - anchor.loc[train]
                if "ridge" in name:
                    fill = xt.median().fillna(0)
                    model = make_pipeline(StandardScaler(), Ridge(alpha=50))
                    model.fit(xt.fillna(fill), np.arcsinh(truth / 20))
                    difference = 20 * np.sinh(model.predict(xv.fillna(fill)))
                    joblib.dump({"estimator": model, "fill": fill, "features": list(xt)},
                                folder / f"{name}.joblib.gz", compress=3)
                else:
                    model = LGBMRegressor(objective="quantile", alpha=.5, n_estimators=250,
                                         num_leaves=9, min_child_samples=70, n_jobs=2,
                                         verbosity=-1, random_state=17)
                    model.fit(xt, truth)
                    difference = model.predict(xv)
                    save_lightgbm(model, folder / f"{name}.txt.gz")
                points[name] = anchor.loc[test].to_numpy() + difference
            fill = all_x.loc[train].median().fillna(0)
            px, vx = all_x.loc[train].fillna(fill), all_x.loc[test].fillna(fill)
            fitted, neural_state = neural(px, (y - anchor.loc[train]).to_numpy(), vx,
                                          frame.loc[train, "delivery_date"], frame.loc[test, "delivery_date"],
                                          target, "LSTM", {"all": np.ones(train.sum(), bool)}, threads=1)
            points["median_plus_lstm"] = fitted["all"] + anchor.loc[test].to_numpy()
            joblib.dump({"state": neural_state["all"], "fill": fill, "features": list(all_x)},
                        folder / "median_plus_lstm.joblib.gz", compress=3)
            for name, x in [("spike_model", all_x), ("spike_weather_load", simple)]:
                event = y.gt(200)
                alarm = LGBMClassifier(n_estimators=140, max_depth=3, num_leaves=7,
                                       learning_rate=.04, min_child_samples=60, n_jobs=2,
                                       class_weight="balanced", verbosity=-1, random_state=17)
                alarm.fit(x.loc[train], event)
                risk[name] = alarm.predict_proba(x.loc[test])[:, 1]
                save_lightgbm(alarm, folder / f"{name}.txt.gz")
            keep = controls.loc[controls.target.eq(target) & controls.year.eq(year)]
            wanted = ["recent_tree_q55_rolling_bias_21d", "recent_tree", "spread_q60_half_blend",
                      "direct_capacity_q50", "previous_gas_gas_lightgbm"]
            for name, scored in keep.loc[keep.model.isin(wanted)].groupby("model"):
                aligned = scored.set_index("delivery_start_utc").reindex(ids.delivery_start_utc)
                np.testing.assert_allclose(aligned.actual, actual)
                points[name] = aligned.prediction.to_numpy()
            # Actual test rows and model hyperparameters are identical for all
            # storage runs. Fit only on complete rows with the storage inputs.
            eligible = storage[STORAGE_FEATURES].notna().all(axis=1)
            if eligible[train].sum() >= 1800 and eligible[test].all():
                for name, xx in [
                        ("matched_headroom", all_x),
                        ("matched_battery_rating", pd.concat([all_x, storage[["battery_power_gw"]]], axis=1)),
                        ("matched_battery_dispatch", pd.concat([all_x, storage[STORAGE_FEATURES]], axis=1))]:
                    train_match = train & eligible
                    learner = LGBMRegressor(objective="quantile", alpha=.55, n_estimators=280,
                                            num_leaves=9, min_child_samples=65, n_jobs=2,
                                            verbosity=-1, random_state=17)
                    learner.fit(xx.loc[train_match], frame.loc[train_match, label] - anchor.loc[train_match])
                    points[name] = learner.predict(xx.loc[test]) + anchor.loc[test].to_numpy()
                    groups[name] = f"{int(train_match.sum())}_matched_train"
                    save_lightgbm(learner, folder / f"{name}.txt.gz")
            hours = pd.DatetimeIndex(ids.delivery_start_utc).tz_convert("America/Chicago").hour
            for name, pred in points.items():
                reports.append({"target": target, "year": year, "model": name,
                                "cohort": groups.get(name, "all_hours"), **metrics(actual, pred, hours),
                                **{f"caught_at_{b}_false": matched_alert_count(actual, pred, b) for b in (0, 5, 10)}})
                rows.append(ids.assign(target=target, year=year, model=name, actual=actual, prediction=pred))
            for name, probabilities in risk.items():
                reports.append({"target": target, "year": year, "model": name, "cohort": "alert_only",
                                "above_200_hours": int((actual > 200).sum()),
                                **{f"caught_at_{b}_false": matched_alert_count(actual, probabilities, b) for b in (0, 5, 10)}})
                rows.append(ids.assign(target=target, year=year, model=name, actual=actual, spike_score=probabilities))
            pd.DataFrame(reports).to_csv(output / "hourly_metrics.csv", index=False)
            pd.concat(rows, ignore_index=True).to_parquet(output / "hourly_predictions.parquet", index=False)
            print(target, year, sorted((round(np.abs(p-actual).mean(), 3), n)
                                       for n, p in points.items())[:6], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "previous", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
