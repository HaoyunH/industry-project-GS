"""Capture pre-issue ancillary prices, reliability adders and zonal price dispersion."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor
import joblib

from .http import session
from .outages import DOCUMENT
from .rt15_experiment import score
from .rt_dispatch import TRAIN_START, TEST_START, END, QUARTER, time_utc
from .price_stress import matched_alert_count

PRODUCTS = {"capacity": 24891, "adders": 13221}


def reports(cache, name, dates):
    path = cache / f"{name}.json"
    if not path.exists():
        response = session().get("https://www.ercot.com/misapp/servlets/IceDocListJsonWS",
                                 params={"reportTypeId": PRODUCTS[name]}, timeout=30)
        response.raise_for_status()
        path.write_bytes(response.content)
    listing = json.loads(path.read_text())["ListDocsByRptTypeRes"]["DocumentList"]
    docs = pd.DataFrame([r["Document"] for r in listing if r["Document"]["FriendlyName"].endswith("_csv")])
    docs["posted"] = pd.to_datetime(docs.PublishDate, utc=True)
    docs = docs.sort_values("posted")
    idx = pd.DatetimeIndex(docs.posted).searchsorted(dates, side="right") - 1
    if idx.min() < 0:
        raise ValueError("Report listing lacks pre-issue coverage")
    return docs.iloc[np.unique(idx)].to_dict("records")


def read_payload(blob):
    with ZipFile(BytesIO(blob)) as zip_file:
        file, = [n for n in zip_file.namelist() if n.lower().endswith(".csv")]
        return pd.read_csv(BytesIO(zip_file.read(file)))


def capture(cache, name, *, start=TRAIN_START, end=END, cadence=QUARTER):
    dates = pd.date_range(start, end, freq=cadence, inclusive="left")
    docs = reports(cache, name, dates)
    print(name, len(docs), "reports", flush=True)
    raw = cache / name
    raw.mkdir(exist_ok=True)

    def parse(doc):
        path = raw / f"{doc['DocID']}.zip"
        if not path.exists():
            with session() as client:
                result = client.get(DOCUMENT, params={"doclookupId": doc["DocID"]}, timeout=30)
                result.raise_for_status()
                path.write_bytes(result.content)
        content = path.read_bytes()
        frame = read_payload(content)
        stamp = time_utc(frame.SCEDTimestamp.iloc[0], frame.RepeatedHourFlag.iloc[0])
        if stamp > doc["posted"] or frame.SCEDTimestamp.nunique() != 1:
            raise ValueError("Invalid source SCED timestamp")
        values = (frame.set_index("ASType").CappedMCPC.add_prefix("mcpc_").to_dict()
                  if name == "capacity" else
                  frame.iloc[0][["RTRDPA", "SystemLambda", "RTOLHSL", "RTOLLSL", "RTDNCLR", "RTDERS"]].to_dict())
        return values | {"published_at_utc": doc["posted"], "sced_time_utc": stamp,
                         "document_id": doc["DocID"], "sha256": hashlib.sha256(content).hexdigest()}
    with ThreadPoolExecutor(max_workers=10) as pool:
        result = pd.DataFrame(pool.map(parse, docs))
    result.to_parquet(cache / f"{name}_signals.parquet", index=False)


def join_signals(rows, features, prefix):
    desired = ["published_at_utc", "sced_time_utc", "document_id", "sha256"]
    signal_names = [name for name in features if name not in desired]
    right = features.rename(columns={name: f"{prefix}_{name}" for name in desired})
    posted = prefix + "_published_at_utc"
    right[posted] = pd.to_datetime(right[posted], utc=True).astype("datetime64[ns, UTC]")
    result = pd.merge_asof(rows.sort_values("issue_at_utc"), right.sort_values(posted),
                           left_on="issue_at_utc", right_on=posted,
                           direction="backward", tolerance=QUARTER)
    return result, signal_names


def spatial(cache, dispatch):
    ledger = pd.read_parquet(dispatch / "sced_north.parquet")
    rows = []
    for row in ledger.itertuples(index=False):
        blob = (cache / "sced" / f"{row.doc_id}.zip").read_bytes()
        if hashlib.sha256(blob).hexdigest() != row.sha256:
            raise ValueError("SCED source hash mismatch")
        frame = read_payload(blob)
        points = frame.loc[frame.SettlementPoint.isin(["HB_NORTH", "HB_HOUSTON", "HB_SOUTH", "HB_WEST"])]
        values = points.set_index("SettlementPoint").LMP
        if len(values) != 4 or not np.isclose(values["HB_NORTH"], row.lmp):
            raise ValueError("SCED hub data mismatch")
        rows.append({"published_at_utc": row.published, "sced_time_utc": row.run,
                     "document_id": row.doc_id, "sha256": row.sha256,
                     "hub_spread": values.max() - values.min(),
                     "north_minus_others": values["HB_NORTH"] - values.drop("HB_NORTH").median()})
    return pd.DataFrame(rows)


def evaluate(cache, rt_cache, dispatch, output):
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(dispatch / "fixed_rule_predictions.csv", parse_dates=[
        "issue_at_utc", "actual_published_at"])
    frame.issue_at_utc = frame.issue_at_utc.astype("datetime64[ns, UTC]")
    sections = {}
    for name in PRODUCTS:
        features = pd.read_parquet(cache / f"{name}_signals.parquet")
        frame, sections[name] = join_signals(frame, features, name)
    archived_spatial = cache / "sced_hubs.parquet"
    spatial_features = pd.read_parquet(archived_spatial) if archived_spatial.exists() else spatial(rt_cache, dispatch)
    frame, sections["hubs"] = join_signals(frame, spatial_features, "hubs")
    spatial_features.to_parquet(output / "sced_hubs.parquet", index=False)
    frame["sced_move"] = frame.sced_last - frame.sced_mean
    frame["corrected_sced"] = frame.sced_last + frame.RTRDPA
    stress = frame.SystemLambda.ge(200)
    frame["stress_guided_rtd"] = frame.sced_last + np.where(
        stress, .25 * (frame.rtd_mean - frame.sced_last), 0)
    frame["stress_guided_rtd_with_ramp"] = frame.stress_guided_rtd + np.where(
        stress, .5 * frame.sced_move.clip(lower=0), 0)
    for name, columns in sections.items():
        if frame[columns].isna().any().any():
            raise ValueError(f"Incomplete signals for {name}")
    train = frame.issue_at_utc.lt(TEST_START) & frame.actual_published_at.le(TEST_START)
    test = frame.issue_at_utc.ge(TEST_START)
    x = frame[["sced_last", "sced_move", "rtd_first", "rtd_mean", "rtd_ramp",
               "last_settlement"] + [c for cols in sections.values() for c in cols]]
    controls = ["previous_lightgbm", "sced_last", "corrected_sced", "rtd_mean",
                "stress_guided_rtd", "stress_guided_rtd_with_ramp"]
    rows = []
    def summarize(mask, name, model_names):
        selected = frame.loc[mask]
        for model in model_names:
            pred = selected[model].to_numpy()
            row = score(selected.actual.to_numpy(), pred)
            rows.append({"test": name, "model": model, **row,
                         "caught_at_1_false": matched_alert_count(selected.actual, pred, 1)})
    summarize(slice(None), "fixed_rule_all", controls)
    for name, columns in [
            ("linear_sced_residual", ["sced_move", "rtd_first", "rtd_mean", "rtd_ramp", "last_settlement", "sced_last"]),
            ("linear_grid_residual", list(x)),
            ("linear_regional_residual", ["sced_move", "rtd_ramp"] + sections["hubs"] + sections["capacity"])]:
        estimator = QuantileRegressor(quantile=.5, alpha=.03, solver="highs")
        estimator.fit(x.loc[train, columns], frame.loc[train].eval("actual - sced_last"))
        frame.loc[test, name] = frame.loc[test, "sced_last"] + estimator.predict(x.loc[test, columns])
        joblib.dump({"estimator": estimator, "features": columns, "anchor": "sced_last"},
                    output / f"{name}.joblib.gz", compress=3)
        controls.append(name)
    original = pd.read_csv(dispatch / "predictions.csv", parse_dates=["issue_at_utc"])
    frame["previous_median_regression"] = original.set_index("issue_at_utc").forecast_rtd_median_regression.reindex(frame.issue_at_utc).to_numpy()
    summarize(test, "future_holdout", controls + ["previous_median_regression"])
    pd.DataFrame(rows).to_csv(output / "quarter_metrics.csv", index=False)
    frame.to_parquet(output / "quarter_predictions.parquet", index=False)
    for name in PRODUCTS:
        pd.read_parquet(cache / f"{name}_signals.parquet").to_parquet(output / f"{name}_signals.parquet", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--capture", choices=list(PRODUCTS))
    p.add_argument("--rt-cache", type=Path)
    p.add_argument("--dispatch", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.capture:
        capture(a.cache, a.capture)
    else:
        evaluate(a.cache, a.rt_cache, a.dispatch, a.output)
