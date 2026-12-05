"""Replay 15-minute North Hub settlement with earlier five-minute ERCOT reports."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO, StringIO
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

TZ = "America/Chicago"
FIVE = pd.Timedelta(minutes=5)
QUARTER = pd.Timedelta(minutes=15)
TRAIN_START = pd.Timestamp("2026-11-10 01:00", tz=TZ).tz_convert("UTC")
TEST_START = pd.Timestamp("2026-11-12", tz=TZ).tz_convert("UTC")
END = pd.Timestamp("2026-11-15", tz=TZ).tz_convert("UTC")


def time_utc(value, flag):
    if flag not in ("Y", "N"):
        raise ValueError(f"Invalid repeated-hour flag: {flag}")
    return pd.Timestamp(value).tz_localize(TZ, ambiguous=flag == "N").tz_convert("UTC")


def fetch_reports(cache, product, fetch=True, *, start=TRAIN_START, end=END, rtd_history=1,
                  skip_expired=False):
    listing = cache / f"{product}_listing.json"
    if not listing.exists() and fetch:
        code = {"sced": 12300, "rtd": 13073}[product]
        response = session().get("https://www.ercot.com/misapp/servlets/IceDocListJsonWS",
                                 params={"reportTypeId": code}, timeout=40)
        response.raise_for_status()
        listing.write_bytes(response.content)
    documents = [row["Document"] for row in json.loads(listing.read_text())
                 ["ListDocsByRptTypeRes"]["DocumentList"]]
    csv_docs = [row for row in documents if row["FriendlyName"].endswith("_csv")]
    table = pd.DataFrame(csv_docs).assign(
        published=lambda f: pd.to_datetime(f.PublishDate, utc=True)).sort_values("published")
    issues = pd.date_range(start, end, freq=QUARTER, inclusive="left")
    latest = pd.DatetimeIndex(table.published).searchsorted(issues, side="right") - 1
    if latest.min() < 2:
        raise ValueError("Listing lacks pre-issue reports")
    width = rtd_history if product == "rtd" else 3
    if not 1 <= width <= 3:
        raise ValueError("Collect between one and three dispatch vintages")
    indices = np.unique(np.concatenate([latest - i for i in range(width)]))
    docs = table.iloc[np.unique(indices)].to_dict("records")
    raw = cache / product
    raw.mkdir(exist_ok=True)
    if skip_expired:
        now = pd.Timestamp.now(tz="UTC")
        expired = [doc for doc in docs if pd.Timestamp(doc["ExpiredDate"]) <= now
                   and not (raw / f"{doc['DocID']}.zip").exists()]
        omitted = {doc["DocID"] for doc in expired}
        if omitted:
            docs = [doc for doc in docs if doc["DocID"] not in omitted]
            pd.DataFrame(expired)[["DocID", "PublishDate", "ExpiredDate"]].to_csv(
                cache / f"{product}_expired_unavailable.csv", index=False)
        print(f"{len(omitted)} expired and unavailable documents", flush=True)
    print(product, len(docs), "original documents", flush=True)

    def read(doc):
        path = raw / f"{doc['DocID']}.zip"
        if not path.exists():
            if not fetch:
                raise FileNotFoundError(path)
            with session() as client:
                response = client.get(DOCUMENT, params={"doclookupId": doc["DocID"]}, timeout=35)
                response.raise_for_status()
                content = response.content
            with ZipFile(BytesIO(content)) as archive:
                if not any(name.endswith(".csv") for name in archive.namelist()):
                    raise ValueError("Report contains no CSV")
            path.write_bytes(content)
        content = path.read_bytes()
        artifact_hash = hashlib.sha256(content).hexdigest()
        with ZipFile(BytesIO(content)) as archive:
            member, = [name for name in archive.namelist() if name.endswith(".csv")]
            # Select only rows for the chosen hub prior to parsing.
            source = StringIO(archive.read(member).decode("utf-8-sig"))
            relevant = [source.readline()] + [line for line in source if ",HB_NORTH," in line]
        result = []
        for row in csv.DictReader(relevant):
            run_column = "SCEDTimestamp" if product == "sced" else "RTDTimestamp"
            run = time_utc(row[run_column], row["RepeatedHourFlag"])
            published = doc["published"]
            if run > published:
                raise ValueError("Dispatch run is later than its posted time")
            ending = (time_utc(row["IntervalEnding"], row["IntervalRepeatedHourFlag"])
                      if product == "rtd" else run)
            if product == "rtd" and run >= ending:
                raise ValueError("Invalid indicative price horizon")
            result.append((run, published, ending, float(row["LMP"]), doc["DocID"], artifact_hash))
        if not result:
            raise ValueError(f"Missing North Hub data in {path.name}")
        return result

    with ThreadPoolExecutor(max_workers=10) as pool:
        rows = [row for records in pool.map(read, docs) for row in records]
    result = pd.DataFrame(rows, columns=["run", "published", "ending", "lmp", "doc_id", "sha256"])
    result.to_parquet(cache / f"{product}_north.parquet", index=False)


def features(settlements, sced, rtd, *, start=TRAIN_START, end=END):
    raw = settlements.sort_values(["delivery_start_utc", "published_at_utc"]).drop_duplicates(
        "delivery_start_utc").set_index("delivery_start_utc")
    sced = sced.sort_values("published").drop_duplicates("run", keep="first")
    rtd = rtd.sort_values("published")
    forecasts = {p: group.set_index("ending").lmp
                 for p, group in rtd.groupby("published")}
    publications = pd.DatetimeIndex(list(forecasts))
    sced_publications = pd.DatetimeIndex(sced.published)
    rows = []
    for issue in pd.date_range(start, end, freq=QUARTER, inclusive="left"):
        index = publications.searchsorted(issue, side="right") - 1
        s_index = sced_publications.searchsorted(issue, side="right") - 1
        eligible = raw.loc[(raw.published_at_utc <= issue) & (raw.index < issue)]
        if index < 0 or s_index < 2 or eligible.empty or issue not in raw.index:
            continue
        rtd_stamp = publications[index]
        sced_stamp = sced_publications[s_index]
        if issue - min(rtd_stamp, sced_stamp) > QUARTER:
            continue
        vals = forecasts[rtd_stamp].reindex([issue + FIVE * i for i in (1, 2, 3)])
        if vals.isna().any():
            continue
        recent = sced.iloc[s_index-2:s_index+1].lmp
        answer = raw.loc[issue]
        last = eligible.iloc[-1]
        rows.append({"issue_at_utc": issue, "delivery_end_utc": issue + QUARTER,
                     "actual": answer.price, "actual_published_at": answer.published_at_utc,
                     "last_settlement": last.price, "last_settlement_published": last.published_at_utc,
                     "sced_last": recent.iloc[-1], "sced_mean": recent.mean(),
                     "sced_published": sced_stamp, "rtd_published": rtd_stamp,
                     "rtd_first": vals.iloc[0], "rtd_mean": vals.mean(),
                     "rtd_ramp": vals.iloc[-1] - vals.iloc[0]})
    return pd.DataFrame(rows)


def evaluate(cache, output, legacy):
    output.mkdir(parents=True, exist_ok=True)
    settlements = pd.read_csv(cache / "original_publications.csv",
                              parse_dates=["delivery_start_utc", "published_at_utc"])
    data = features(settlements, pd.read_parquet(cache / "sced_north.parquet"),
                    pd.read_parquet(cache / "rtd_north.parquet"))
    before = data.issue_at_utc.lt(TEST_START) & data.actual_published_at.le(TEST_START)
    test = data.loc[data.issue_at_utc.ge(TEST_START)].copy()
    previous = pd.read_parquet(legacy).loc[lambda f: f.run.eq("2026_publication_checked_lag2")]
    previous = previous.set_index("issue_at_utc").reindex(test.issue_at_utc)
    if previous.lightgbm_change.isna().any():
        raise ValueError("Missing prior forecasts on the same RTD test intervals")
    np.testing.assert_allclose(test.actual, previous.actual)
    columns = ["last_settlement", "sced_last", "sced_mean", "rtd_first", "rtd_mean", "rtd_ramp"]
    model = QuantileRegressor(quantile=.5, alpha=.03, solver="highs")
    model.fit(data.loc[before, columns], data.loc[before, "actual"])
    point = {"previous_lightgbm": previous.lightgbm_change.to_numpy(),
             "rtd_sced_average": (test.rtd_mean + test.sced_last) / 2,
             "rtd_median_regression": model.predict(test[columns])}
    table = {name: test[name] for name in ("last_settlement", "sced_last", "rtd_mean")}
    table.update(point)
    for name, values in table.items():
        test[f"forecast_{name}"] = values
    metrics = [{"model": name, **score(test.actual.to_numpy(), np.asarray(values))}
               for name, values in table.items()]
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
    # A rule with no fitted parameters also covers the earlier stress event.
    # Keep those observations separate from the fitted model's holdout.
    matched = pd.read_parquet(legacy).loc[lambda f: f.run.eq("2026_publication_checked_lag2")]
    prior_point = matched.set_index("issue_at_utc").reindex(data.issue_at_utc)
    np.testing.assert_allclose(data.actual, prior_point.actual)
    wider = data.assign(previous_lightgbm=prior_point.lightgbm_change.to_numpy())
    rules = ["last_settlement", "previous_lightgbm", "sced_last", "rtd_mean"]
    pd.DataFrame([{"model": name, **score(wider.actual.to_numpy(), wider[name].to_numpy())}
                  for name in rules]).to_csv(output / "fixed_rule_metrics.csv", index=False)
    wider.to_csv(output / "fixed_rule_predictions.csv", index=False)
    data.to_parquet(output / "feature_panel.parquet", index=False)
    test.to_csv(output / "predictions.csv", index=False)
    joblib.dump({"estimator": model, "features": columns}, output / "rtd_regression.joblib.gz", compress=3)
    for name in ("rtd", "sced"):
        pd.read_parquet(cache / f"{name}_north.parquet").to_parquet(output / f"{name}_north.parquet", index=False)
    metadata = {"train_first": str(data.loc[before, "issue_at_utc"].min()),
                "test_first": str(TEST_START), "test_end_exclusive": str(END),
                "train_rows": int(before.sum()), "test_rows": len(test),
                "test_expected": int((END - TEST_START) / QUARTER),
                "input_timestamps": "Original ERCOT publication metadata",
                "settlement_point": "HB_NORTH", "features": columns}
    (output / "contract.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(pd.DataFrame(metrics).round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--collect", choices=["sced", "rtd"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--legacy", type=Path)
    args = parser.parse_args()
    if args.collect:
        fetch_reports(args.cache, args.collect)
    else:
        evaluate(args.cache, args.output, args.legacy)
