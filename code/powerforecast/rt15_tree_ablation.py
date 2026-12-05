"""Matched quarter-hour tree test of original load/wind and cleared auction prices."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor

from .prospective import interval_map
from .rt15_experiment import score
from .rt15_fundamentals import align, download, listing
from .rt15_production import CORE, design, timing
from .rt15_sequence_research import EVENT_START, QUIET_START, QUARTER
from .rt_grid_signals import read_payload

AUCTION_REPORT = 12331


def normalize_auction(blob, doc):
    data = read_payload(blob)
    data = data.loc[data.SettlementPoint.eq("HB_NORTH")]
    dates = pd.to_datetime(data.DeliveryDate, format="%m/%d/%Y")
    hours = data.HourEnding.astype(str).str.extract(r"^(\d{1,2})(?::00)?$", expand=False).astype(int)
    if not (hours.between(1, 24) & data.DSTFlag.isin(["Y", "N"])).all():
        raise ValueError("Invalid date shape in cleared auction")
    maps = {day: interval_map(day) for day in dates.unique()}
    delivery = pd.to_datetime([maps[day][(hour, repeated == "Y")]
                               for day, hour, repeated in zip(dates, hours, data.DSTFlag)], utc=True)
    frame = pd.DataFrame({"delivery_hour": delivery, "posted": doc["posted"], "doc_id": doc["DocID"],
                          "sha256": hashlib.sha256(blob).hexdigest(),
                          "value": pd.to_numeric(data.SettlementPointPrice).to_numpy()})
    if frame.empty or frame.delivery_hour.duplicated().any() or frame.delivery_hour.le(doc["posted"]).any():
        raise ValueError("Expected a unique North Hub auction price posted before each delivery hour")
    return frame


def collect(panel, cache, output):
    frame = pd.read_parquet(panel)
    docs = listing(AUCTION_REPORT, cache / "dam_listing.json")
    start, stop = frame.issue_at_utc.min(), frame.issue_at_utc.max()
    docs = docs.loc[docs.posted.between(start-pd.Timedelta(days=3), stop)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        frames = list(pool.map(lambda doc: normalize_auction(download(doc["DocID"], cache), doc),
                               docs.to_dict("records")))
    ledger = pd.concat(frames, ignore_index=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_parquet(output, index=False)


def settlement_lags(frame, path):
    ledger = pd.read_csv(path, parse_dates=["delivery_start_utc", "published_at_utc"])
    ledger = ledger.sort_values("published_at_utc").drop_duplicates("delivery_start_utc")
    original = ledger.set_index("delivery_start_utc")
    if (original.published_at_utc < original.index + QUARTER).any():
        raise ValueError("Settlement posted before its interval ended")
    issues = pd.DatetimeIndex(frame.issue_at_utc)
    latest = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
    result = pd.DataFrame(index=frame.index)
    for lag in (2, 3, 4, 5, 6, 8, 16):
        observed = original.reindex(issues - lag * QUARTER)
        valid = observed.published_at_utc.le(issues)
        result[f"settled_lag{lag}"] = np.where(valid, observed.price.to_numpy(), np.nan)
        stamp = pd.Series(observed.published_at_utc.where(valid).array, index=frame.index)
        latest = latest.where(latest.notna() & (stamp.isna() | latest.ge(stamp)), stamp)
    return result, latest


def run(quarter, inputs, auction, settlements, output):
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(quarter).merge(pd.read_parquet(inputs), on="issue_at_utc", validate="one_to_one")
    timing(frame)
    frame = align(frame, pd.read_parquet(auction), "da", max_age=pd.Timedelta(hours=48))
    frame = frame.rename(columns={"da_mw": "cleared_da_price"})
    if frame.da_posted_at.gt(frame.issue_at_utc).any():
        raise ValueError("Auction data after issue")
    base = design(frame)[CORE].copy()
    lags, last_posting = settlement_lags(frame, settlements)
    operational = base.join(lags)
    # Fair comparisons use identical rows, hyperparameters, target and anchor within each baseline.
    add = {"price_only": [], "plus_load": ["load_gw"], "plus_wind": ["wind_gw"],
           "plus_load_wind": ["load_gw", "wind_gw"], "plus_cleared_da": ["cleared_da_price"],
           "plus_load_wind_da": ["load_gw", "wind_gw", "cleared_da_price"]}
    extras = design(frame)[["load_gw", "wind_gw"]].assign(cleared_da_price=frame.cleared_da_price)
    admitted = np.isfinite(operational.join(extras)).all(axis=1)
    rows, forecasts = [], []
    for split, start, stop in [("spike_day", EVENT_START, QUIET_START),
                               ("quiet", QUIET_START, frame.issue_at_utc.max()+QUARTER)]:
        train = admitted & frame.issue_at_utc.lt(start) & frame.actual_published_at.le(start)
        test = admitted & frame.issue_at_utc.ge(start) & frame.issue_at_utc.lt(stop)
        actual = frame.loc[test, "actual"].to_numpy()
        if not train.any() or not test.any():
            raise ValueError("No rows on matched data")
        saved = frame.loc[test, ["issue_at_utc", "actual", "cleared_da_price", "da_posted_at", "da_doc_id",
                                 "load_mw", "load_posted_at", "load_doc_id", "wind_mw", "wind_posted_at",
                                 "wind_doc_id"]].assign(split=split, lag_latest_publication=last_posting[test])
        for name, price_features, anchor in [
                ("settlement_history", lags, "last_settlement"),
                ("live_price_signals", operational, "sced_last")]:
            y = frame.actual-frame[anchor]
            for scenario, extra in add.items():
                x = price_features.join(extras[extra])
                for model_name, model in (
                    ("bagged", RandomForestRegressor(n_estimators=60, min_samples_leaf=6, random_state=17, n_jobs=1)),
                    ("lightgbm", LGBMRegressor(n_estimators=75, max_depth=3, num_leaves=7, min_child_samples=12,
                                             learning_rate=.05, objective="quantile", alpha=.5,
                                             verbosity=-1, n_jobs=1, random_state=17))):
                    label = f"{name}_{model_name}_{scenario}"
                    model.fit(x.loc[train], y.loc[train])
                    pred = model.predict(x.loc[test]) + frame.loc[test, anchor].to_numpy()
                    saved[label] = pred
                    path = output / split
                    path.mkdir(exist_ok=True)
                    joblib.dump({"estimator": model, "features": list(x), "anchor": anchor},
                                path / f"{label}.joblib.gz", compress=3)
                    rows.append({"split": split, "price_features": name, "model": model_name,
                                 "inputs": scenario, "n_train": int(train.sum()),
                                 **score(actual, pred)})
        forecasts.append(saved)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / "tree_metrics.csv", index=False)
    pd.concat(forecasts, ignore_index=True).to_csv(output / "tree_predictions.csv", index=False)
    print(metrics[["split", "price_features", "model", "inputs", "n_train", "n", "mae"]].round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quarter", type=Path, required=True)
    p.add_argument("--auction", type=Path, required=True)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--settlements", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--collect", type=Path)
    a = p.parse_args()
    if a.collect:
        collect(a.quarter, a.collect, a.auction)
    else:
        run(a.quarter, a.inputs, a.auction, a.settlements, a.output)
