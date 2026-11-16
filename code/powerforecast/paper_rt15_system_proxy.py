"""Paper-era North Hub comparison with recovered system price archives."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
import torch
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

from .paper_rt15 import recurrent
from .paper_rt15_historical_hubs import event_cohorts
from .rt15_experiment import score
from .rt15_system_archive import latest
from .rt_dispatch import FIVE, QUARTER, TZ

BOUNDARY = pd.Timestamp("2015-01-01", tz=TZ).tz_convert("UTC")
CALENDAR = ["minute_of_day", "weekday", "month"]
MARKET = ["day_ahead", "day_ahead_gap"]
PHYSICAL = ["load_24h_mw", "load_48h_mw", "wind_mw_24h", "solar_mw_24h"]
SYSTEM = ["lag_system_now", "lag_system_15min", "lag_system_previous_avg", "lag_system_old_quarter",
          "system_change", "previous_north_basis"]


def features(panel, reports, lag):
    issue = panel.index
    time_shift = {
        -offset: latest(issue - offset * FIVE, reports, lag).set_axis(issue)
        for offset in (0, 1, 2, 3, 4, 5)
    }
    now = time_shift[0]
    prices = pd.DataFrame({offset: source.system_lambda for offset, source in time_shift.items()})
    x = panel.assign(
        lag_system_now=prices[0],
        lag_system_15min=prices[-3],
        lag_system_previous_avg=prices[[0, -1, -2]].mean(axis=1, skipna=False),
        lag_system_old_quarter=prices[[-3, -4, -5]].mean(axis=1, skipna=False),
        system_change=prices[0]-prices[-3],
        supply_limit_mw=now.supply_limit_mw,
        limit_change_mw=now.supply_limit_mw-time_shift[-3].supply_limit_mw,
        current_run=now.run,
    )
    x["previous_north_basis"] = x.lag_2 - x.lag_system_old_quarter
    return x


def classical(train, test, columns, key, folder):
    fitted = [
        ("median_tree", LGBMRegressor(objective="quantile", alpha=.5, n_estimators=110,
                                     num_leaves=15, min_child_samples=48, n_jobs=1,
                                     verbosity=-1, random_state=17), True),
        ("robust_linear", make_pipeline(RobustScaler(), HuberRegressor(max_iter=2000)), True),
        ("bagged_60", RandomForestRegressor(n_estimators=60, bootstrap=True, max_features=1.,
                                            n_jobs=3, random_state=17), False),
    ]
    result = {}
    for family, model, change in fitted:
        target = train.actual - train.lag_2 if change else train.actual
        model.fit(train[columns], target)
        forecast = model.predict(test[columns])
        name = f"{family}_{key}"
        result[name] = forecast + test.lag_2 if change else forecast
        joblib.dump({"model": model, "features": columns, "fit_residual": change},
                    folder / f"{name}.joblib.gz", compress=3)
    return result


def run(panel_path, physical_paths, output):
    output.mkdir(parents=True, exist_ok=True)
    models = output / "models"
    models.mkdir(exist_ok=True)
    panel = pd.read_parquet(panel_path).sort_index()
    reports = pd.concat([pd.read_parquet(path) for path in physical_paths], ignore_index=True).sort_values("run")
    if reports.run.duplicated().any():
        raise ValueError("Overlapping published archive time series")
    matched = {lag: features(panel, reports, lag) for lag in (1, 5)}
    history = [column for column in panel if column.startswith("lag_")]
    core = history + CALENDAR + MARKET + PHYSICAL
    joint = core + SYSTEM + ["supply_limit_mw", "limit_change_mw"]
    common = matched[1].dropna(subset=joint).index.intersection(matched[5].dropna(subset=joint).index)
    training = common[common + 2*QUARTER <= BOUNDARY]
    testing = common[common >= BOUNDARY]
    train = matched[1].loc[training]
    test = matched[1].loc[testing]
    out = {"older_settlement": test.lag_2, "cleared_day_ahead": test.day_ahead}
    out.update(classical(train, test, core, "archive_base", models))

    rnn_columns = history[:16] + CALENDAR + history[16:]
    scales = {"minute_of_day": 1440., "weekday": 7., "month": 12.}
    for delay in (None, 1, 5):
        key = "archive_base" if delay is None else f"sced_{delay}min"
        full = matched[1 if delay is None else delay]
        rnn_frame = full.assign(**{name: full[name]/scale for name, scale in scales.items()})
        extras = [] if delay is None else SYSTEM[:4]
        prediction, bundle = recurrent(rnn_frame.loc[training], rnn_frame.loc[testing],
                                       rnn_columns + extras, residual=True, epochs=10)
        out[f"rnn_{key}"] = prediction
        torch.save(bundle | {"calendar_divisors": scales, "assumed_sced_lag_minutes": delay,
                             "last_train_delivery": str(training.max())},
                   models / f"rnn_{key}.pt")
        if delay is not None:
            test_delay = full.loc[testing]
            out[f"system_basis_{delay}min"] = test_delay.lag_system_now + test_delay.previous_north_basis
            out.update(classical(full.loc[training], test_delay, joint, key, models))

    predictions = test[["actual"]].assign(**out)
    episodes = event_cohorts(panel.actual)
    episodes = episodes.loc[episodes.event_start.ge(BOUNDARY)].merge(
        predictions.reset_index(names="quarter"), on="quarter", validate="many_to_one")
    windows = {"all": predictions, "over_200": predictions.loc[predictions.actual.gt(200)]}
    windows.update({name: rows for name, rows in episodes.groupby("phase")})
    summaries = []
    for phase, rows in windows.items():
        for model in out:
            summaries.append({"phase": phase, "model": model, "train_n": len(training),
                              **score(rows.actual.to_numpy(), rows[model].to_numpy())})
    pd.DataFrame(summaries).to_csv(output / "metrics.csv", index=False)
    episodes.to_csv(output / "event_predictions.csv", index=False)
    predictions.to_parquet(output / "predictions.parquet")
    pd.DataFrame([{"train_start": training.min(), "train_end": training.max(), "test_start": testing.min(),
                   "test_end": testing.max(), "train_n": len(training), "test_n": len(testing)}]
                  ).to_csv(output / "sample.csv", index=False)
    print("Train", len(training), "held-out", len(testing), "episodes", episodes.event_start.nunique(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--system", type=Path, required=True, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.panel, args.system, args.output)
