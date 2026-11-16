"""Replay saved quarter-hour input rows using a persisted model and its contract."""
import argparse
import gzip
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import Booster

from .rt15_experiment import FITTED


def predict(folder, inputs):
    contract = json.loads((folder / "contract.json").read_text())
    features = contract["features_in_order"]
    if inputs.empty or not np.isfinite(inputs[features].to_numpy()).all():
        raise ValueError("Expected complete finite model inputs")
    issue = pd.to_datetime(inputs.issue_at_utc, utc=True)
    quarter = pd.Timedelta("15min")
    if issue.isna().any() or issue.duplicated().any() or not issue.eq(issue.dt.floor("15min")).all():
        raise ValueError("Expected unique issue timestamps on the quarter-hour grid")
    for name in (name for name in features if name.startswith("price_lag_")):
        offset = int(name.rsplit("_", 1)[1])
        published = pd.to_datetime(inputs["source_published_" + name.removeprefix("price_")], utc=True)
        earliest = issue - (offset - 1) * quarter
        if not (published.le(issue) & published.ge(earliest)).all():
            raise ValueError(f"Price data outside permitted timing for {name}")
    result = pd.DataFrame({"issue_at_utc": issue})
    result["delivery_start_utc"] = issue
    result["delivery_end_utc"] = issue + quarter
    last_price = inputs[contract["persistence"]].to_numpy()
    result["last_eligible_price"] = last_price
    median = pd.read_csv(folder / "weekday_quarter_median.csv").set_index(
        ["weekday", "quarter_of_day"]).price
    local = issue.dt.tz_convert("America/Chicago")
    index = pd.MultiIndex.from_arrays([local.dt.dayofweek, local.dt.hour * 4 + local.dt.minute // 15])
    result["weekday_quarter_median"] = median.reindex(index).fillna(contract["median_default"]).to_numpy()
    for name in FITTED:
        if name.startswith("lightgbm"):
            with gzip.open(folder / f"{name}.txt.gz", "rt") as stream:
                model = Booster(model_str=stream.read())
            forecast = model.predict(inputs[features], num_threads=1)
        else:
            model = joblib.load(folder / f"{name}.joblib.gz")
            forecast = model.predict(inputs[features])
        result[name] = forecast + last_price if name.endswith("_change") else forecast
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame = pd.read_parquet(args.input)
    predictions = predict(args.bundle / "models" / args.run, frame.loc[frame.run.eq(args.run)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
