"""Fit and serve an ERCOT North Hub quarter-hour forecast with publication cutoffs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import LinearRegression, QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .rt15_data import normalize as normalize_settlement
from .rt15_experiment import score
from .rt15_fundamentals import PRODUCTS, download, listing, normalize
from .rt_dispatch import FIVE, QUARTER, TEST_START, time_utc
from .rt_grid_signals import read_payload

CORE = ["sced_move", "rtd_gap", "rtd_ramp", "settlement_gap", "lambda_gap"]
PHYSICAL = ["load_gw", "wind_gw", "solar_gw", "net_load_gw", "adequacy_gw"]
MARKET_REPORTS = {"sced": 12300, "rtd": 13073, "settlement": 12301, "lambda": 13221}


def design(frame):
    x = pd.DataFrame(index=frame.index)
    x["sced_move"] = frame.sced_last - frame.sced_mean
    x["rtd_gap"] = frame.rtd_mean - frame.sced_last
    x["rtd_ramp"] = frame.rtd_ramp
    x["settlement_gap"] = frame.last_settlement - frame.sced_last
    x["lambda_gap"] = frame.SystemLambda - frame.sced_last
    for name in PRODUCTS:
        x[f"{name}_gw"] = frame[f"{name}_mw"] / 1000.
    x["net_load_gw"] = x.load_gw - x.wind_gw - x.solar_gw
    return x


def timing(frame):
    for name in ["sced_published", "rtd_published", "last_settlement_published",
                 "adders_published_at_utc", *[f"{p}_posted_at" for p in PRODUCTS]]:
        posted = pd.to_datetime(frame[name], utc=True).dropna()
        if (posted > frame.loc[posted.index, "issue_at_utc"]).any():
            raise ValueError(f"{name} would leak information after issue")


def fit(quarter, inputs, output):
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(quarter).merge(pd.read_parquet(inputs), on="issue_at_utc",
                                            validate="one_to_one")
    timing(frame)
    x = design(frame)
    eligible = np.isfinite(x).all(axis=1)
    cutoff_before_spike = pd.Timestamp("2026-11-11T06:00:00Z")
    rows, predictions = [], []
    for split, cutoff, stop in [("pre_spike_train", cutoff_before_spike, TEST_START),
                                ("forward_holdout", TEST_START, frame.issue_at_utc.max()+QUARTER)]:
        train = eligible & frame.actual_published_at.le(cutoff) & frame.issue_at_utc.lt(cutoff)
        test = eligible & frame.issue_at_utc.ge(cutoff) & frame.issue_at_utc.lt(stop)
        if not train.any() or not test.any():
            raise ValueError("Missing matched quarter-hour rows")
        pred = frame.loc[test, ["issue_at_utc", "actual", "sced_last", "stress_guided_rtd_with_ramp",
                                "load_mw", "wind_mw", "solar_mw", "adequacy_mw",
                                *[f"{p}_posted_at" for p in PRODUCTS]]].copy()
        specifications = [("price_change", CORE, "sced_last"),
                          ("physical_change", CORE + PHYSICAL, "sced_last"),
                          ("settlement_change", CORE + PHYSICAL, "last_settlement")]
        for name, keys, anchor in specifications:
            model = make_pipeline(StandardScaler(), QuantileRegressor(quantile=.50, alpha=.05,
                                                                        solver="highs"))
            model.fit(x.loc[train, keys], (frame.actual - frame[anchor]).loc[train])
            pred[name] = frame.loc[test, anchor] + model.predict(x.loc[test, keys])
            if split == "forward_holdout":
                joblib.dump({"estimator": model, "features": keys, "model": name,
                             "anchor": anchor,
                             "training_max_publication": str(frame.loc[train, "actual_published_at"].max())},
                            output / f"{name}.joblib.gz", compress=3)
        pred["split"] = split
        pred["settled_price_persistence"] = frame.loc[test, "last_settlement"]
        ar = LinearRegression().fit(frame.loc[train, ["last_settlement"]], frame.loc[train, "actual"])
        pred["fitted_settled_price_ar1"] = ar.predict(frame.loc[test, ["last_settlement"]])
        for name in ("settled_price_persistence", "fitted_settled_price_ar1",
                     "sced_last", "stress_guided_rtd_with_ramp",
                     "price_change", "physical_change", "settlement_change"):
            rows.append({"split": split, "model": name, "train_n": int(train.sum()),
                         "ar_coefficient": float(ar.coef_[0]) if name == "fitted_settled_price_ar1" else None,
                         **score(pred.actual.to_numpy(), pred[name].to_numpy())})
        predictions.append(pred)
    pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "predictions.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)


def _market_row(product, blob, doc, issue):
    f = read_payload(blob)
    posted = doc["posted"]
    doc_id = doc["DocID"]
    if product == "settlement":
        f = f.loc[f.SettlementPointName.eq("HB_NORTH")]
        source = f[["DeliveryDate", "DeliveryHour", "DeliveryInterval", "DSTFlag", "SettlementPointPrice"]]
        row = normalize_settlement(source.itertuples(index=False, name=None)).iloc[0]
        end = row.delivery_start_utc + QUARTER
        if end > posted or issue - end > 3*QUARTER:
            return {}
        return {"last_settlement": row.price, "last_settlement_published": posted,
                "last_settlement_doc_id": doc_id}
    if product == "lambda":
        f = f.iloc[0]
        time = time_utc(f.SCEDTimestamp, f.RepeatedHourFlag)
        if not time <= posted or issue-time > 2*FIVE:
            return {}
        return {"SystemLambda": float(f.SystemLambda), "adders_published_at_utc": posted,
                "lambda_doc_id": doc_id}
    if product == "sced":
        point = f.loc[f.SettlementPoint.eq("HB_NORTH")].iloc[0]
        time = time_utc(point.SCEDTimestamp, point.RepeatedHourFlag)
        if not time <= posted or issue-time > 3*FIVE:
            return {}
        return {"sced_last": float(point.LMP), "sced_run": time,
                "sced_published": posted, "sced_doc_id": doc_id}
    f = f.loc[f.SettlementPoint.eq("HB_NORTH")]
    dates = [time_utc(t, flag) for t, flag in zip(f.IntervalEnding, f.IntervalRepeatedHourFlag)]
    run = time_utc(f.RTDTimestamp.iloc[0], f.RepeatedHourFlag.iloc[0])
    if not run <= posted or issue-run > 2*FIVE:
        return {}
    forward = pd.Series(f.LMP.to_numpy(), index=pd.DatetimeIndex(dates)).reindex(
        [issue + i*FIVE for i in (1, 2, 3)])
    if forward.isna().any():
        return {}
    return {"rtd_mean": float(forward.mean()), "rtd_ramp": float(forward.iloc[-1]-forward.iloc[0]),
            "rtd_published": posted, "rtd_doc_id": doc_id}


def fetch_live(issue, features):
    names = dict(MARKET_REPORTS) if features else {k: MARKET_REPORTS[k] for k in ("sced", "settlement")}
    if set(features).intersection(PHYSICAL):
        names.update({k: v[0] for k, v in PRODUCTS.items()})

    def fetch(name, report):
        docs = listing(report)
        recent = docs.loc[docs.posted.le(issue) & docs.posted.ge(issue-pd.Timedelta(hours=3))]
        rows = []
        for doc in reversed(recent.tail(3 if name == "sced" else 2).to_dict("records")):
            try:
                blob = download(doc["DocID"])
                if name in PRODUCTS:
                    data = normalize(name, blob, doc)
                    data = data.loc[data.delivery_hour.eq(issue.floor("h"))]
                    if not data.empty:
                        row = data.iloc[0]
                        return {f"{name}_mw": row.value, f"{name}_posted_at": row.posted,
                                f"{name}_doc_id": row.doc_id}
                else:
                    row = _market_row(name, blob, doc, issue)
                    if row:
                        rows.append(row)
                        if name != "sced":
                            return row
            except (requests.RequestException, BadZipFile, KeyError, ValueError, IndexError):
                continue
        if rows:
            found = pd.DataFrame(rows).drop_duplicates("sced_run").sort_values("sced_run")
            last = found.iloc[-1].to_dict()
            if issue-last["sced_run"] > 2*FIVE:
                return {}
            last["sced_mean"] = found.sced_last.mean() if len(found) == 3 else np.nan
            return last
        return {}

    result = {"issue_at_utc": issue}
    errors = []
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        pending = {name: pool.submit(fetch, name, report) for name, report in names.items()}
        for name, future in pending.items():
            try:
                row = future.result()
                result.update(row)
                if not row:
                    errors.append(name)
            except (requests.RequestException, ValueError, KeyError):
                errors.append(name)
    result["missing_sources"] = errors
    for col in ["sced_last", "sced_mean", "rtd_mean", "rtd_ramp", "last_settlement", "SystemLambda",
                *[f"{p}_mw" for p in PRODUCTS]]:
        result.setdefault(col, np.nan)
    for col in ["sced_published", "rtd_published", "last_settlement_published",
                "adders_published_at_utc", *[f"{p}_posted_at" for p in PRODUCTS]]:
        result.setdefault(col, pd.NaT)
    return result


def forecast(row, bundle=None):
    frame = pd.DataFrame([row])
    issue = pd.Timestamp(row["issue_at_utc"])
    if issue.tzinfo is None or issue != issue.floor("15min"):
        raise ValueError("Expected a timezone-aware quarter-hour forecast issue")
    timing(frame)
    anchor = row["sced_last"]
    if not np.isfinite(anchor):
        anchor = row["last_settlement"]
        if not np.isfinite(anchor):
            raise ValueError("No fresh published SCED or settled price")
        return float(anchor), "last_settlement_fallback"
    if bundle is not None:
        trained = pd.Timestamp(bundle["training_max_publication"])
        if trained > issue:
            raise ValueError("Model training labels were unavailable at issue")
        x = design(frame)[bundle["features"]]
        fitted_anchor = row[bundle["anchor"]]
        if np.isfinite(x.to_numpy()).all() and np.isfinite(fitted_anchor):
            return float(fitted_anchor + bundle["estimator"].predict(x)[0]), bundle["model"]
    return float(anchor), "last_sced"


def live(output, bundle, replay_issue, activate=False):
    now = pd.Timestamp.now(tz="UTC")
    issue = pd.Timestamp(replay_issue).tz_convert("UTC") if replay_issue else now.floor("15min")
    if issue > now or issue != issue.floor("15min"):
        raise ValueError("Issue must be a past or current UTC quarter boundary")
    grace = pd.Timedelta(seconds=90)
    if not replay_issue and now-issue > grace:
        raise ValueError("Run within 90 seconds after the quarter-hour boundary")
    if activate and bundle is None:
        raise ValueError("Activating a challenger requires a model bundle")
    model = joblib.load(bundle) if bundle else None
    row = fetch_live(issue, model["features"] if model else ())
    pred, used = forecast(row)
    shadow = None
    if model is not None:
        challenger_price, challenger_name = forecast(row, model)
        if challenger_name == model["model"]:
            shadow = {"price_usd_mwh": challenger_price, "model": challenger_name}
            if activate:
                pred, used = challenger_price, challenger_name
    generated = pd.Timestamp.now(tz="UTC")
    if not replay_issue and generated-issue > grace:
        raise ValueError("Forecast missed the publication deadline")
    data = {"issue_at_utc": issue, "delivery_start_utc": issue,
            "delivery_end_utc": issue+QUARTER, "generated_at_utc": generated,
            "settlement_point": "HB_NORTH", "price_usd_mwh": pred, "model": used,
            "mode": "historical_list_replay" if replay_issue else "live",
            "missing_sources": row["missing_sources"], "shadow_forecast": shadow,
            "source_metadata": {k: v for k, v in row.items()
                                if k.endswith(("_doc_id", "_published", "_published_at_utc", "_posted_at"))
                                and pd.notna(v)}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, mode="w", delete=False) as stream:
        stream.write(json.dumps(data, default=str, indent=2) + "\n")
        temporary = Path(stream.name)
    temporary.replace(output)
    print(json.dumps(data, default=str), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    for field in ("quarter", "inputs", "output"):
        train.add_argument(f"--{field}", type=Path, required=True)
    serve = commands.add_parser("serve")
    serve.add_argument("--output", type=Path, required=True)
    serve.add_argument("--bundle", type=Path)
    serve.add_argument("--replay-issue")
    serve.add_argument("--activate-challenger", action="store_true")
    a = p.parse_args()
    if a.command == "train":
        fit(a.quarter, a.inputs, a.output)
    else:
        live(a.output, a.bundle, a.replay_issue, a.activate_challenger)
