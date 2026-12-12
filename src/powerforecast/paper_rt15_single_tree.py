"""Replay the paper's 50-split single tree on a common North Hub test sample."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from .paper_rt15 import price_design
from .rt15_experiment import score
from .rt_dispatch import QUARTER

BOUNDARY = pd.Timestamp("2015-01-01", tz="America/Chicago").tz_convert("UTC")


def run(source, output):
    output.mkdir(parents=True, exist_ok=True)
    prices = pd.concat([pd.read_parquet(source / f"prices_{year}.parquet") for year in (2014, 2015)])
    levels = {lag: price_design(prices, lag) for lag in (1, 2)}
    common = levels[1].index.intersection(levels[2].index)
    before = common[common + 2*QUARTER <= BOUNDARY]
    after = common[common >= BOUNDARY]
    test_index = pd.DatetimeIndex(pd.Series(after).sample(frac=.30, random_state=17)).sort_values()
    mixed_pool = before.append(after.difference(test_index))
    mixed = pd.DatetimeIndex(pd.Series(mixed_pool).sample(n=len(before), random_state=17)).sort_values()
    metrics, predictions = [], []
    for lag, panel in levels.items():
        test = panel.loc[test_index]
        for split, train_index in (("earlier_training_only", before), ("mixed_years_same_training_count", mixed)):
            train = panel.loc[train_index]
            for model, columns in (("settlement_persistence", [f"lag_{lag}"]),
                                   ("single_tree_2h_only", ["lag_8"]),
                                   ("single_tree_all_price_lags", panel.columns.drop("actual").tolist())):
                uses_training = model != "settlement_persistence"
                if not uses_training:
                    pred = test[columns[0]].to_numpy()
                    overlap = 0
                else:
                    tree = DecisionTreeRegressor(max_leaf_nodes=51, min_samples_leaf=6, random_state=17)
                    tree.fit(train[columns], train.actual)
                    pred = tree.predict(test[columns])
                    joblib.dump({"model": tree, "features": columns, "training_design": split,
                                 "price_lag": lag}, output / f"{split}_lag{lag}_{model}.joblib.gz", compress=3)
                    periods = [int(column[4:]) for column in columns if column.startswith("lag_")]
                    reaches_test = np.column_stack([(test_index + period*QUARTER).isin(train_index)
                                                    for period in periods])
                    overlap = int(reaches_test.any(axis=1).sum())
                metrics.append({"split": split, "price_lag_quarters": lag, "model": model,
                                "n_train": len(train) if uses_training else 0,
                                "train_in_2015": int((train.index >= BOUNDARY).sum()) if uses_training else 0,
                                "test_used_as_train_history": overlap,
                                **score(test.actual.to_numpy(), pred)})
                predictions.append(pd.DataFrame({"issue_at_utc": test.index, "split": split, "lag": lag,
                                                 "model": model, "actual": test.actual.to_numpy(),
                                                 "prediction": pred}))
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame({"cutoff_utc": before}).to_csv(output / "chronological_training_rows.csv", index=False)
    pd.DataFrame({"cutoff_utc": mixed}).to_csv(output / "mixed_training_rows.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(output / "predictions.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.prices, args.output)
