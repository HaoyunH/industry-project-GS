"""Short-window next-day RT replay with original adequacy and outage reports."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .battery_experiment import metrics
from .hourly_price_challengers import archive_series, lookup, market_features, recent_shape
from .grid_notices import catalog, features
from .http import session
from .outages import DOCUMENT, normalize
from .price_stress import matched_alert_count, seasonal
from .prospective import interval_map
from .rt_grid_signals import read_payload

START, SPLIT, STOP = "2026-10-16", "2026-10-31", "2026-11-15"
ADEQUACY = ["AvailCapGen", "AvailCapReserve", "OfflineAvailableMWTotal",
            "CapREGUP_RRS_ECRS_NSPINTotal", "CapGenResNorth"]
OUTAGES = ["outage_resource_mw", "outage_resource_north_mw", "outage_renewable_mw"]


def schedule(cache):
    ledger = []
    for name in ["adequacy", "outages"]:
        source = json.loads((cache / f"{name}.json").read_text())["ListDocsByRptTypeRes"]["DocumentList"]
        docs = [row["Document"] for row in source if row["Document"]["FriendlyName"].endswith("_csv")]
        table = pd.DataFrame(docs)
        table["posted"] = pd.to_datetime(table.PublishDate, utc=True)
        table = table.sort_values("posted")
        for day in pd.date_range(START, STOP, inclusive="left"):
            issue = (day - pd.Timedelta(hours=15)).tz_localize("America/Chicago").tz_convert("UTC")
            eligible = table.loc[table.posted.le(issue) & table.posted.ge(issue - pd.Timedelta(hours=3))]
            if not eligible.empty:
                doc = eligible.iloc[-1]
                ledger.append((name, day, issue, doc.posted, doc.DocID))
    return ledger


def adequacy(blob):
    frame = read_payload(blob)
    dates = pd.to_datetime(frame.DeliveryDate)
    maps = {day: interval_map(day) for day in dates.unique()}
    def resolve(day, label, repeat):
        hour = int(label.split(":")[0])
        return maps[day].get((hour, repeat == "Y"), pd.NaT)
    utc = [resolve(day, label, flag) for day, label, flag in
           zip(dates, frame.HourEnding, frame.RepeatedHourFlag)]
    return frame[ADEQUACY].assign(delivery_start_utc=pd.to_datetime(utc, utc=True)).dropna(
        subset=["delivery_start_utc"])


def collect(cache):
    path = cache / "operating"
    path.mkdir(exist_ok=True)

    def read(task):
        name, day, issue, posted, doc = task
        dest = path / f"{doc}.zip"
        if not dest.exists():
            with session() as client:
                resp = client.get(DOCUMENT, params={"doclookupId": doc}, timeout=35)
                resp.raise_for_status()
                dest.write_bytes(resp.content)
        blob = dest.read_bytes()
        f = adequacy(blob) if name == "adequacy" else normalize(blob, posted, doc)
        f = f.loc[f.delivery_start_utc.isin(interval_map(day).values())]
        if f.delivery_start_utc.duplicated().any():
            raise ValueError("Ambiguous UTC report")
        return name, f.assign(issue_at_utc=issue, **{f"{name}_posted_at": posted,
            f"{name}_docid": doc, f"{name}_sha256": hashlib.sha256(blob).hexdigest()})

    with ThreadPoolExecutor(max_workers=8) as pool:
        frames = list(pool.map(read, schedule(cache)))
    for name in ["adequacy", "outages"]:
        pd.concat([f for group, f in frames if group == name], ignore_index=True).to_parquet(
            cache / f"hourly_{name}.parquet", index=False)


def run(cache, rt_cache, output):
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([{"delivery_start_utc": time, "delivery_date": day,
                          "issue_at_utc": (day - pd.Timedelta(hours=15)).tz_localize(
                              "America/Chicago").tz_convert("UTC")}
                          for day in pd.date_range(START, STOP, inclusive="left")
                          for time in interval_map(day).values()])
    for name in ["adequacy", "outages"]:
        f = pd.read_parquet(cache / f"hourly_{name}.parquet")
        frame = frame.merge(f, on=["delivery_start_utc", "issue_at_utc"], how="left", validate="one_to_one")
        admitted = frame[f"{name}_posted_at"].le(frame.issue_at_utc)
        if not admitted[frame[f"{name}_posted_at"].notna()].all():
            raise ValueError("Future report in training or test")
    rt, da = archive_series(rt_cache)
    frame["actual"] = lookup(rt, pd.DatetimeIndex(frame.delivery_start_utc))
    market = pd.concat([market_features(frame, rt, da), recent_shape(frame, rt, da)], axis=1)
    base = seasonal(rt, frame, 2026, 6)
    frame["six_week_median"] = np.where(np.isfinite(base), base, seasonal(rt, frame, 2026))
    # Shared vintage coverage, including November's ambiguous repeated hour exclusion.
    eligible = frame[ADEQUACY + OUTAGES + ["actual"]].notna().all(axis=1)
    test = eligible & frame.delivery_date.ge(SPLIT)
    first_issue = frame.loc[test, "issue_at_utc"].min()
    train = eligible & (frame.delivery_start_utc + pd.Timedelta(hours=2)).le(first_issue)
    if min(train.sum(), test.sum()) < 200:
        raise ValueError("Insufficient matched vintage coverage")
    # Prior daily prices used for calibration are from final archives.
    actual = frame.loc[test, "actual"].to_numpy()
    feature_design = {"market": market,
                      "market_adequacy": pd.concat([market, frame[ADEQUACY]], axis=1),
                      "market_outages": pd.concat([market, frame[OUTAGES]], axis=1),
                      "market_adequacy_outages": pd.concat([market, frame[ADEQUACY + OUTAGES]], axis=1)}
    paths = sorted(cache.glob("notices_*.html"))
    normalized = cache / "notice_catalog.csv"
    if paths or normalized.exists():
        notices = (catalog(paths) if paths else pd.read_csv(
            normalized, parse_dates=["start", "end", "posted"]))
        notices.to_csv(output / "notice_catalog.csv", index=False)
        flags = features(frame, notices)
        frame = pd.concat([frame, flags], axis=1)
        feature_design["market_notices"] = pd.concat([market, flags], axis=1)
    points = ["six_week_median"]
    for scenario, x in feature_design.items():
        for alpha in [.03, .10, .30]:
            name = f"{scenario}_a{int(alpha * 100):02}"
            model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  QuantileRegressor(quantile=.55, alpha=alpha, solver="highs"))
            model.fit(x.loc[train], frame.loc[train].eval("actual - six_week_median"))
            frame.loc[test, name] = frame.loc[test, "six_week_median"] + model.predict(x.loc[test])
            joblib.dump({"estimator": model, "features": list(x)}, output / f"operating_{name}.joblib.gz", compress=3)
            points.append(name)
    hours = frame.loc[test].delivery_start_utc.dt.tz_convert("America/Chicago").dt.hour
    scores = []
    for name in points:
        pred = frame.loc[test, name].to_numpy()
        scores.append({"model": name, "train_hours": int(train.sum()),
                       **metrics(actual, pred, hours), "caught_at_5_false": matched_alert_count(actual, pred, 5)})
    frame["split"] = np.select([train, test], ["train", "test"], default="unavailable")
    frame.to_parquet(output / "operating_predictions.parquet", index=False)
    pd.DataFrame(scores).to_csv(output / "operating_metrics.csv", index=False)
    print(pd.DataFrame(scores).round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--rt-cache", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.collect:
        collect(args.cache)
    else:
        run(args.cache, args.rt_cache, args.output)
