"""Fixed 15-minute North Hub forecast comparison with explicit price availability."""
import argparse
import gzip
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import DATA
from .rt15_data import INTERVAL

LAGS = (0, 1, 2, 3, 7, 15, 95)
FITTED = ("ridge_change", "bagged_60", "lightgbm_level", "lightgbm_change")


def save_lightgbm(model, path):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.write(model.booster_.model_to_string())


def design(prices, minimum_lag):
    source = prices.sort_values(["delivery_start_utc", "published_at_utc"])
    # Use each interval's first retained report throughout; a later revision cannot leak back.
    source = source.drop_duplicates("delivery_start_utc").set_index("delivery_start_utc")
    issue = source.index
    local = issue.tz_convert("America/Chicago")
    frame = pd.DataFrame(index=issue, data={"actual": source.price, "weekday": local.dayofweek,
                         "quarter_of_day": local.hour * 4 + local.minute // 15})
    columns = []
    for offset in LAGS:
        lag = minimum_lag + offset
        earlier = source.reindex(issue - lag * INTERVAL)
        published = pd.DatetimeIndex(earlier.published_at_utc)
        available = published <= issue
        name = f"price_lag_{lag}"
        frame[name] = np.where(available, earlier.price.to_numpy(), np.nan)
        frame[f"source_published_lag_{lag}"] = published.where(available)
        columns.append(name)
    first, second = columns[:2]
    frame["latest_move"] = frame[first] - frame[second]
    for name, values, period in [("daily", frame.quarter_of_day, 96),
                                  ("weekly", frame.weekday * 96 + frame.quarter_of_day, 672),
                                  ("yearly", local.dayofyear, 365.2425)]:
        for operation, fn in [("sin", np.sin), ("cos", np.cos)]:
            column = f"{name}_{operation}"
            frame[column] = fn(2 * np.pi * values / period)
            columns.append(column)
    columns.append("latest_move")
    return frame.dropna(subset=columns), columns


def historical_prices(cache, years, delay_minutes):
    tables = [pd.read_parquet(cache / f"prices_{year}.parquet") for year in years]
    prices = pd.concat(tables, ignore_index=True)
    if prices.delivery_start_utc.duplicated().any():
        raise ValueError("Duplicate settlement intervals across archive years")
    prices["published_at_utc"] = (prices.delivery_start_utc + INTERVAL
                                  + pd.Timedelta(minutes=delay_minutes))
    return prices


def fit(train, columns, first):
    x = train[columns]
    level = train.actual
    change = level - train[first]
    return {
        "ridge_change": make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(x, change),
        "bagged_60": RandomForestRegressor(
            n_estimators=60, max_features=1., max_leaf_nodes=255,
            min_samples_leaf=12, bootstrap=True, n_jobs=1, random_state=17).fit(x, level),
        "lightgbm_level": lightgbm().fit(x, level),
        "lightgbm_change": lightgbm().fit(x, change),
    }


def lightgbm():
    return LGBMRegressor(objective="quantile", alpha=.5, num_leaves=15,
                         n_estimators=250, learning_rate=.035, min_child_samples=64,
                         reg_lambda=10, random_state=17, verbosity=-1, n_jobs=1)


def score(actual, pred):
    error = pred - actual
    high = actual > 200
    alarm = pred > 200
    return {
        "n": len(error), "mae": float(np.mean(abs(error))), "bias": float(np.mean(error)),
        "rmse": float(np.sqrt(np.mean(error**2))), "above_200_count": int(high.sum()),
        "above_200_mae": float(np.mean(abs(error[high]))) if high.any() else None,
        "above_200_detected": int((high & alarm).sum()),
        "above_200_false_alerts": int((~high & alarm).sum()),
    }


def assert_train_publications(years, first_issue):
    listing = json.loads((DATA / "raw/context/rt_archive_listing.json").read_text())
    publications = {r["Document"]["FriendlyName"]: pd.Timestamp(r["Document"]["PublishDate"])
                    for r in listing["ListDocsByRptTypeRes"]["DocumentList"]}
    if any(publications[f"RTMLZHBSPP_{year}"] > first_issue for year in years):
        raise ValueError("Full annual training archive was not yet available")


def compare(cache, output):
    runs = [
        ("2024_archive", (2023,), ("2024-02-01", "2025-01-01"), 1, 0),
        ("2024_archive", (2023,), ("2024-02-01", "2025-01-01"), 2, 5),
        ("2025_archive", (2023, 2024), ("2025-02-01", "2026-01-01"), 1, 0),
        ("2025_archive", (2023, 2024), ("2025-02-01", "2026-01-01"), 2, 5),
        ("2026_publication_checked", (2023, 2024, 2025), ("2026-11-09", "2026-11-15"), 2, 5),
    ]
    output.mkdir(parents=True, exist_ok=True)
    metrics, predictions, audit = [], [], []
    for period, years, (start, stop), minimum_lag, delay in runs:
        bounds = pd.DatetimeIndex([start, stop]).tz_localize("America/Chicago").tz_convert("UTC")
        assert_train_publications(years, bounds[0])
        label = f"{period}_lag{minimum_lag}"
        is_recent = period.startswith("2026")
        history = historical_prices(cache, years if is_recent else (*years, years[-1] + 1), delay)
        rows, columns = design(history, minimum_lag)
        local_year = rows.index.tz_convert("America/Chicago").year
        train = rows.loc[(rows.index < bounds[0]) & np.isin(local_year, years)]
        if is_recent:
            capture = pd.read_csv(cache / "original_publications.csv",
                                  parse_dates=["delivery_start_utc", "published_at_utc"])
            rows, _ = design(capture, minimum_lag)
        test = rows.loc[(rows.index >= bounds[0]) & (rows.index < bounds[1])]
        if test.empty or train.empty:
            raise ValueError(f"Empty matched sample: {label}")
        first = columns[0]
        fitted = fit(train, columns, first)
        reference = train.groupby(["weekday", "quarter_of_day"]).actual.median()
        median = reference.reindex(pd.MultiIndex.from_frame(test[["weekday", "quarter_of_day"]]))
        point = {"weekday_quarter_median": median.fillna(train.actual.median()).to_numpy(),
                 "last_eligible_price": test[first].to_numpy()}
        folder = output / "models" / label
        folder.mkdir(parents=True, exist_ok=True)
        for name, model in fitted.items():
            pred = model.predict(test[columns])
            point[name] = pred + test[first].to_numpy() if name.endswith("_change") else pred
            if name.startswith("lightgbm"):
                save_lightgbm(model, folder / f"{name}.txt.gz")
            else:
                joblib.dump(model, folder / f"{name}.joblib.gz", compress=3)
        reference.rename("price").to_csv(folder / "weekday_quarter_median.csv")
        source_cols = [f"source_published_lag_{minimum_lag + offset}" for offset in LAGS]
        saved = test[["actual", *columns, *source_cols]].rename_axis("issue_at_utc").reset_index()
        saved["delivery_start_utc"] = saved.issue_at_utc
        saved["delivery_end_utc"] = saved.issue_at_utc + INTERVAL
        saved["run"] = label
        for name, forecast in point.items():
            saved[name] = forecast
            metrics.append({"run": label, "model": name, **score(test.actual.to_numpy(), forecast)})
        predictions.append(saved)
        row = {"run": label, "training_years": years, "training_n": len(train),
               "first_issue": str(bounds[0]), "stop_exclusive": str(bounds[1]),
               "expected_test_intervals": int((bounds[1] - bounds[0]) / INTERVAL),
               "scored_intervals": len(test), "minimum_input_lag_in_quarters": minimum_lag,
               "training_publication_delay_minutes_assumed": delay,
               "test_publications": "ERCOT original document metadata" if is_recent else "assumed after interval close; final archive prices",
               "features_in_order": columns, "output": "HB_NORTH settlement price, USD/MWh",
               "median_default": float(train.actual.median()), "persistence": first,
               "change_models_add_back": first, "fixed_before_recent_evaluation": True}
        audit.append(row)
        (folder / "contract.json").write_text(json.dumps(row, indent=2) + "\n")
        print(label, len(train), len(test), {n: round(score(test.actual.to_numpy(), p)["mae"], 3)
                                             for n, p in point.items()}, flush=True)
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(output / "predictions.parquet", index=False)
    (output / "runs.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.cache, args.output)
