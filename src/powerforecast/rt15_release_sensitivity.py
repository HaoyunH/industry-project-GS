"""Measure the effect of preceding-quarter settlement availability on a matched replay."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .paper_rt15 import price_design, recurrent
from .rt15_experiment import score
from .rt_dispatch import QUARTER


def publication_table(files):
    columns = ["delivery_start_utc", "published_at_utc"]
    rows = pd.concat([pd.read_csv(file, parse_dates=columns) for file in files], ignore_index=True)
    for name in columns:
        rows[name] = pd.to_datetime(rows[name], utc=True)
    first = rows.sort_values("published_at_utc").drop_duplicates("delivery_start_utc")
    if (first.published_at_utc < first.delivery_start_utc + QUARTER).any():
        raise ValueError("Settlement published before its quarter ended")
    return first.sort_values("delivery_start_utc")


def panel(prices, index, first_lag):
    design = price_design(prices, first_lag).reindex(index).drop(columns="actual")
    posted = prices.set_index("delivery_start_utc").published_at_utc
    for name in design.filter(regex=r"^lag_"):
        offset = int(name.removeprefix("lag_"))
        vintage = posted.reindex(index - offset*QUARTER)
        if offset != 1 and (vintage.isna().any() or (vintage.array > index).any()):
            raise ValueError(f"{name} lacks an original price published by issue")
    if design.isna().any().any():
        raise ValueError("Incomplete feature history on matched quarter")
    return design


def fit_models(x, train, test, anchor, include_rnn):
    outcome = train.actual - anchor.loc[train.index]
    train_x, test_x = x.loc[train.index], x.loc[test.index]
    estimates = {"anchor": anchor.loc[test.index]}
    for name, model in (
        ("median_linear_change", make_pipeline(StandardScaler(), QuantileRegressor(alpha=.03))),
        ("bagged_60", RandomForestRegressor(n_estimators=60, max_features=1., min_samples_leaf=1,
                                             bootstrap=True, random_state=17, n_jobs=1)),
        ("boosted_1024", GradientBoostingRegressor(loss="squared_error", n_estimators=1024,
                                                    learning_rate=.1, max_leaf_nodes=4, max_depth=3,
                                                    random_state=17)),
    ):
        if name == "median_linear_change":
            model.fit(train_x, outcome)
            estimates[name] = anchor.loc[test.index] + model.predict(test_x)
        else:
            model.fit(train_x, train.actual)
            estimates[name] = model.predict(test_x)
            change_model = clone(model)
            change_model.fit(train_x, outcome)
            estimates[f"{name}_change"] = anchor.loc[test.index] + change_model.predict(test_x)
    if include_rnn:
        centers = {"minute_of_day": 1440, "weekday": 7, "month": 12}
        adjusted = x.assign(**{c: x[c] / d for c, d in centers.items()})
        history = adjusted.loc[train.index].assign(actual=train.actual)
        ahead = adjusted.loc[test.index]
        raw, _ = recurrent(history, ahead, x.columns.tolist(), residual=True, epochs=60)
        estimates["three_layer_rnn_change"] = raw
    return estimates


def run(publications, base, extra, output):
    archive = publication_table(publications)
    market = pd.concat([pd.read_parquet(path) for path in [base, extra]], ignore_index=True)
    market = market.sort_values("issue_at_utc").set_index("issue_at_utc")
    if not market.index.is_unique:
        raise ValueError("Matched forecast windows overlap")
    checked_actual = archive.set_index("delivery_start_utc").reindex(market.index)
    if (not np.allclose(checked_actual.price, market.actual)
            or not checked_actual.published_at_utc.eq(market.actual_published_at).all()):
        raise ValueError("Outcome ledger does not match the existing replay")
    first = panel(archive, market.index, 1)
    legal = panel(archive, market.index, 2)
    latest_posted = archive.set_index("delivery_start_utc").published_at_utc.reindex(market.index-QUARTER)
    delays = (latest_posted.array-market.index).total_seconds()
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"issue_at_utc": market.index, "prior_settlement_posted_at_utc": latest_posted.array,
                  "release_delay_seconds": delays, "known_by_cutoff": delays <= 0}).to_csv(
        output / "lag_1_availability.csv", index=False)
    splits = []
    forecasts, metrics = [], []
    spike = pd.Timestamp("2026-11-11T06:00Z")
    quiet = spike+pd.Timedelta(days=1)
    later = quiet+pd.Timedelta(days=3)
    for label, train, test in [
        ("spike_day", spike, (spike, quiet)), ("quiet", quiet, (quiet, later)),
        ("later", quiet, (later, market.index.max()+QUARTER))
    ]:
        fit = market.loc[(market.index < train) & market.actual_published_at.le(train)]
        trial = market.loc[(market.index >= test[0]) & (market.index < test[1])]
        timing = np.asarray(delays[(market.index >= test[0]) & (market.index < test[1])])
        splits.append({"split": label, "n": len(trial), "lag_1_known_by_cutoff": int((timing <= 0).sum()),
                       "median_release_delay_seconds": np.median(timing), "max_delay_seconds": timing.max()})
        for cohort, features, anchor, rnn in [
            ("immediate_settlement_oracle", first, first.lag_1, True),
            ("released_settlement_only", legal, legal.lag_2, True),
            ("released_settlement_and_dispatch", legal.assign(
                latest_dispatch=market.north_sced, dispatch_gap=market.north_sced-legal.lag_2),
             market.north_sced, False),
        ]:
            prices = fit_models(features, fit, trial, anchor, rnn)
            for name, values in prices.items():
                result = score(trial.actual.to_numpy(), np.asarray(values))
                metrics.append({"split": label, "information": cohort, "model": name,
                                "n_train": len(fit), **result})
                forecasts.append(pd.DataFrame({"issue_at_utc": trial.index, "actual": trial.actual.to_numpy(),
                                               "prediction": np.asarray(values), "split": label,
                                               "information": cohort, "model": name}))
    pd.DataFrame(splits).to_csv(output / "release_summary.csv", index=False)
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
    pd.concat(forecasts, ignore_index=True).to_csv(output / "predictions.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publications", nargs="+", type=Path, required=True)
    for arg in ("base", "extra", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
