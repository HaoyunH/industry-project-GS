"""Audit bagged-tree chronology and lag availability on identical 2015 North Hub rows."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from .paper_rt15 import price_design
from .paper_rt15_single_tree import BOUNDARY
from .rt15_experiment import score
from .rt_dispatch import QUARTER, TZ


def overlap(training, test, lags):
    used = np.column_stack([(test+lag*QUARTER).isin(training) for lag in lags])
    return {"test_prices_used_as_training_features": int(used.any(axis=1).sum()),
            "test_prices_used_as_closest_training_price": int(used[:, 0].sum())}


def split_indices(common, lags):
    before = common[common+2*QUARTER <= BOUNDARY]
    after = common[common >= BOUNDARY]
    test = pd.DatetimeIndex(pd.Series(after).sample(frac=.30, random_state=17)).sort_values()
    other = after.difference(test)
    # Sample common sizes so the mixed design does not simply get more training observations.
    mixed_pool = before.append(other)
    mixed = pd.DatetimeIndex(pd.Series(mixed_pool).sample(n=len(before), random_state=17)).sort_values()
    usable = ~np.column_stack([(other-lag*QUARTER).isin(test) for lag in lags]).any(axis=1)
    purged_pool = before.append(other[usable])
    purged = pd.DatetimeIndex(pd.Series(purged_pool).sample(n=len(before), random_state=17)).sort_values()
    splits = {"earlier_only": before, "mixed_dates": mixed, "mixed_no_test_price_as_feature": purged}
    return test, splits


def run(source, output, workers):
    output.mkdir(parents=True, exist_ok=True)
    prices = pd.concat([pd.read_parquet(source/f"prices_{year}.parquet") for year in (2014, 2015)])
    panels = {lag: price_design(prices, lag) for lag in (1, 2)}
    common = panels[1].index.intersection(panels[2].index).sort_values()
    metrics, points = [], []
    for lag, panel in panels.items():
        panel["day_of_year"] = panel.index.tz_convert(TZ).dayofyear
        columns = panel.columns.drop("actual").tolist()
        lags = [int(name[4:]) for name in columns if name.startswith("lag_")]
        test_index, splits = split_indices(common, lags)
        test = panel.loc[test_index]
        high = test.actual.gt(200)
        for split, index in splits.items():
            train = panel.loc[index]
            model = RandomForestRegressor(n_estimators=60, max_features=1., min_samples_leaf=1,
                                          bootstrap=True, oob_score=True, n_jobs=workers, random_state=17)
            model.fit(train[columns], train.actual)
            values = model.predict(test[columns])
            pred = pd.DataFrame({"issue_at_utc": test.index, "lag": lag, "split": split,
                                 "actual": test.actual.to_numpy(), "prediction": values,
                                 "persistence": test[f"lag_{lag}"].to_numpy()})
            points.append(pred)
            usage = overlap(index, test_index, lags)
            if split == "mixed_no_test_price_as_feature" and usage["test_prices_used_as_training_features"]:
                raise ValueError("A purged training row still uses a test price")
            metrics.append({"split": split, "lag": lag, "train": len(train), "train_in_2015": int((index >= BOUNDARY).sum()),
                            **usage, "oob_mae": (train.actual-model.oob_prediction_).abs().mean(),
                            "persistence_mae": (test.actual-test[f"lag_{lag}"]).abs().mean(),
                            "quiet_mae": float(np.abs(values[~high]-test.actual[~high]).mean()),
                            **score(test.actual.to_numpy(), values)})
            joblib.dump({"model": model, "features": columns, "training_rows": index,
                         "test_rows": test_index, "price_lag": lag}, output/f"{split}_lag{lag}.joblib.gz", compress=3)
            print(split, lag, round(metrics[-1]["mae"], 4), flush=True)
    pd.DataFrame(metrics).to_csv(output/"metrics.csv", index=False)
    pd.concat(points, ignore_index=True).to_parquet(output/"predictions.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "output"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
