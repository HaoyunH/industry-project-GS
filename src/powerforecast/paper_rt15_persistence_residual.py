"""Test early-trained corrections to delayed settlement persistence at North Hub."""

import argparse
from pathlib import Path

import joblib
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .paper_rt15 import price_design
from .paper_rt15_historical_hubs import event_cohorts
from .paper_rt15_reserve_tail import complete_events
from .rt15_experiment import score
from .rt_dispatch import QUARTER, TZ

VALIDATION = pd.Timestamp("2014-10-01", tz=TZ)
TEST = pd.Timestamp("2015-01-01", tz=TZ)
BUFFERS = (1, 2)
WEIGHTS = (0., .25, .5, .75, 1.)


def design(prices, lag):
    panel = price_design(prices, lag)
    latest = panel[f"lag_{lag}"]
    recent = panel[[f"lag_{index}" for index in range(lag, lag+8)]]
    angle = panel.minute_of_day / 1440 * (2 * np.pi)
    return panel.assign(
        persistence=latest,
        residual=panel.actual-latest,
        one_move=latest-panel[f"lag_{lag+1}"],
        two_move=latest-panel[f"lag_{lag+2}"],
        recent_gap=latest-recent.median(axis=1),
        recent_range=recent.max(axis=1)-recent.min(axis=1),
        yesterday_gap=latest-panel[f"lag_{lag+95}"],
        hour_sin=np.sin(angle),
        hour_cos=np.cos(angle),
    )


def estimators():
    return {
        "robust_linear": make_pipeline(StandardScaler(), HuberRegressor(max_iter=300)),
        "median_tree": LGBMRegressor(objective="quantile", alpha=.5, n_estimators=150, force_col_wise=True,
                                    num_leaves=15, min_child_samples=96, learning_rate=.045,
                                    random_state=17, n_jobs=2, verbosity=-1),
    }


def run(source, matched, output):
    prices = pd.concat([pd.read_parquet(source/f"prices_{year}.parquet") for year in (2014, 2015)])
    reference = pd.read_parquet(matched).loc[lambda x: x.split.eq("earlier_only")]
    outcomes = prices.set_index("delivery_start_utc").price.sort_index().loc[TEST:]
    phases = event_cohorts(outcomes)
    columns = ["persistence", "one_move", "two_move", "recent_gap", "recent_range", "yesterday_gap",
               "hour_sin", "hour_cos", "weekday", "month"]
    metrics, calibration, forecasts = [], [], []
    output.mkdir(parents=True, exist_ok=True)
    for lag in BUFFERS:
        panel = design(prices, lag)
        training = panel.loc[panel.index+2*QUARTER <= TEST]
        early = training.loc[training.index+2*QUARTER <= VALIDATION]
        validation = training.loc[training.index >= VALIDATION]
        bagged = reference.loc[reference.lag.eq(lag)].set_index("issue_at_utc")
        test = panel.loc[panel.index >= TEST, ["actual", "persistence", *columns[1:]]].copy()
        if not (bagged.actual.eq(test.actual.reindex(bagged.index))
                & bagged.persistence.eq(test.persistence.reindex(bagged.index))).all():
            raise ValueError("The benchmark predictions have different target rows or anchors")
        test["bagged_trees"] = bagged.prediction
        fitted = estimators()
        for name, model in fitted.items():
            model.fit(early[columns], early.residual)
            residual = model.predict(validation[columns])
            errors = [np.abs(validation.residual-weight*residual).mean() for weight in WEIGHTS]
            weight = WEIGHTS[int(np.argmin(errors))]
            calibration.extend({"lag_minutes": 15*lag, "model": name, "weight": option,
                                "validation_mae": error, "selected": option == weight,
                                "presplit_training_rows": len(early), "validation_rows": len(validation),
                                "refit_rows": len(training)}
                               for option, error in zip(WEIGHTS, errors))
            model.fit(training[columns], training.residual)
            test[name] = test.persistence+weight*model.predict(test[columns])
            joblib.dump({"model": model, "features": columns, "residual_weight": weight,
                         "lag_quarters": lag, "train_end": training.index[-1],
                         "test_start": TEST}, output/f"{name}_{15*lag}min.joblib.gz", compress=3)
        test = test.assign(lag_minutes=15*lag)
        complete = complete_events(phases, test.index)
        complete_index = pd.DatetimeIndex(sorted({
            stamp for start, group in complete.groupby("event_start")
            for stamp in pd.date_range(start, group.quarter.max(), freq=QUARTER)
        }))
        for label, sample in (("full_2015", test), ("matched_bagged", test.loc[bagged.index])):
            models = ("persistence", *fitted)
            groups = {"all": sample, "above_200": sample.loc[sample.actual.gt(200)]}
            if label == "matched_bagged":
                models = (*models, "bagged_trees")
            elif not complete.empty:
                groups["whole_events"] = sample.loc[complete_index]
                groups.update({phase: sample.loc[points.quarter] for phase, points in complete.groupby("phase")})
            for group, subset in groups.items():
                metrics.extend({"sample": label, "cohort": group, "lag_minutes": 15*lag, "model": name,
                                **score(subset.actual.to_numpy(), subset[name].to_numpy())}
                               for name in models)
        forecasts.append(test.reset_index())

    pd.DataFrame(metrics).to_csv(output/"metrics.csv", index=False)
    pd.DataFrame(calibration).to_csv(output/"calibration.csv", index=False)
    pd.concat(forecasts, ignore_index=True).to_parquet(output/"predictions.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "matched", "output"):
        parser.add_argument("--"+flag, required=True, type=Path)
    run(**vars(parser.parse_args()))
