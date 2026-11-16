"""Evaluate a 9 a.m. North Hub RT forecast specialized for 19:00–21:59 Central."""
import argparse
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

from .hourly_operating_stress import ADEQUACY, adequacy
from .hourly_price_challengers import archive_series, market_features, recent_shape
from .price_stress import matched_alert_count

CONTROL = "market_adequacy_a03"
CHALLENGER = "evening_availability_overlay"
BASELINES = ["six_week_median", "market_a03", CONTROL]
EVENT_DAY = "2026-11-11"


def build_revision_ledger(operating, documents):
    table = operating[["issue_at_utc", "adequacy_posted_at", "adequacy_docid",
                       "adequacy_sha256"]].dropna().drop_duplicates()
    rows = []
    for doc in table.itertuples(index=False):
        blob = (documents / f"{doc.adequacy_docid}.zip").read_bytes()
        if hashlib.sha256(blob).hexdigest() != doc.adequacy_sha256:
            raise ValueError("Adequacy source digest changed")
        f = adequacy(blob)
        rows.append(f.assign(vintage_issue_at_utc=doc.issue_at_utc,
                             vintage_posted_at_utc=doc.adequacy_posted_at,
                             vintage_docid=doc.adequacy_docid,
                             vintage_sha256=doc.adequacy_sha256))
    return pd.concat(rows, ignore_index=True)


def revisions(frame, ledger):
    issue = frame.issue_at_utc.dt.tz_convert("America/Chicago")
    previous = (issue.dt.tz_localize(None) - pd.DateOffset(days=1)).dt.tz_localize(
        "America/Chicago").dt.tz_convert("UTC")
    keys = frame[["delivery_start_utc", "issue_at_utc"]].assign(vintage_issue_at_utc=previous)
    earlier = keys.merge(ledger, on=["delivery_start_utc", "vintage_issue_at_utc"],
                         how="left", validate="one_to_one")
    valid = earlier.vintage_posted_at_utc.notna()
    if (earlier.loc[valid, "vintage_posted_at_utc"] > earlier.loc[valid, "vintage_issue_at_utc"]).any():
        raise ValueError("Revision would use a report posted after the earlier cutoff")
    earlier.index = frame.index
    change = (frame[ADEQUACY] - earlier[ADEQUACY]).div(1000).add_prefix("revision_gw_")
    return change, earlier[["vintage_posted_at_utc", "vintage_docid", "vintage_sha256"]]


def estimator(x, frame, train, evening, *, weight=2, quantile=.60, alpha=.01):
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          QuantileRegressor(quantile=quantile, alpha=alpha, solver="highs"))
    residual = frame.actual - frame.six_week_median
    model.fit(x.loc[train], residual.loc[train],
              quantileregressor__sample_weight=np.where(evening.loc[train], weight, 1.))
    return model


def score(frame, model, subset, label):
    selected = frame.loc[subset]
    pred = selected[model]
    error = pred - selected.actual
    high = selected.actual.gt(200)
    called = pred.gt(200)
    return {"model": model, "window": label, "hours": len(selected),
            "mae": error.abs().mean(), "bias": error.mean(), "rmse": np.sqrt(np.mean(error ** 2)),
            "actual_above_200": int(high.sum()), "caught_above_200": int((high & called).sum()),
            "false_alarms_above_200": int((~high & called).sum()),
            "caught_at_5_false": matched_alert_count(selected.actual, pred, 5)}


def paired_days(frame):
    by_day = frame.groupby("delivery_date", sort=True)
    rows = []
    for day, g in by_day:
        old = g[CONTROL] - g.actual
        new = g[CHALLENGER] - g.actual
        rows.append({"delivery_date_central": str(day.date()), "hours": len(g),
                     "control_mae": old.abs().mean(), "challenger_mae": new.abs().mean(),
                     "control_bias": old.mean(), "challenger_bias": new.mean(),
                     "spike_hours": int(g.actual.gt(200).sum())})
    return pd.DataFrame(rows)


def original_hourly_prices(path):
    reports = pd.read_csv(path, parse_dates=["delivery_start_utc", "published_at_utc"])
    original = reports.sort_values("published_at_utc").drop_duplicates("delivery_start_utc")
    ends = original.delivery_start_utc + pd.Timedelta(minutes=15)
    if (original.published_at_utc < ends).any():
        raise ValueError("Settlement posted before its interval ended")
    hourly = original.set_index("delivery_start_utc").price.resample("h").agg(["mean", "size"])
    return hourly.loc[hourly["size"].eq(4), "mean"]


def combine_forecasts(delivery, has_adequacy, ordinary, specialized, fallback):
    evening = delivery.dt.tz_convert("America/Chicago").dt.hour.between(19, 21)
    return ordinary.mask(evening, specialized).where(has_adequacy, fallback)


def run(operating, ledger, rt_cache, output):
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(operating).sort_values("delivery_start_utc", ignore_index=True)
    train = frame.split.eq("train")
    test = frame.split.eq("test")
    first_issue = frame.loc[test, "issue_at_utc"].min()
    if (frame.loc[train, "delivery_start_utc"] + pd.Timedelta(hours=2) > first_issue).any():
        raise ValueError("Training delivery is too recent for the first test forecast")
    known = frame.adequacy_posted_at.notna()
    if (frame.loc[known, "adequacy_posted_at"] > frame.loc[known, "issue_at_utc"]).any():
        raise ValueError("Adequacy report release is later than issue")
    evening = frame.delivery_start_utc.dt.tz_convert("America/Chicago").dt.hour.between(19, 21)
    if not (train.any() and (test & evening).any()):
        raise ValueError("Empty evaluation")
    rt, da = archive_series(rt_cache)
    market = market_features(frame, rt, da).join(recent_shape(frame, rt, da))
    availability = frame[ADEQUACY].div(1000).add_prefix("published_gw_")
    change, audit = revisions(frame, pd.read_parquet(ledger))
    frame = pd.concat([frame, change, audit], axis=1)
    options = [
        ("weighted_market_only", market, {}),
        ("weighted_availability", market.join(availability), {}),
        ("weighted_availability_revisions", market.join(availability).join(change), {}),
        ("unweighted_availability", market.join(availability), {"weight": 1}),
        ("weighted_median_availability", market.join(availability), {"quantile": .50}),
    ]
    for name, x, params in options:
        model = estimator(x, frame, train, evening, **params)
        frame.loc[test, name] = frame.loc[test, "six_week_median"] + model.predict(x.loc[test])
        joblib.dump({"estimator": model, "features": x.columns.tolist(), "anchor": "six_week_median",
                     "trained_before": str(first_issue), "input_units": "capacity in GW"},
                    output / f"{name}.joblib.gz", compress=3)
    # Serve the specialized forecast only during the agreed evening hours.
    # If there is no timely adequacy record the stable fallback is the median.
    frame[CHALLENGER] = combine_forecasts(frame.delivery_start_utc, known, frame[CONTROL],
                                         frame.weighted_availability, frame.six_week_median)
    event = frame.delivery_date.eq(EVENT_DAY)
    scope = [(test, "all_hours"), (test & evening, "19_to_22_central"),
             (test & evening & ~event, "evening_excluding_nov11"),
             (test & evening & event, "nov11_evening")]
    results = [score(frame, name, rows, label)
               for name in BASELINES + [name for name, _, _ in options] + [CHALLENGER]
               for rows, label in scope]
    original_path = rt_cache / "original_publications.csv"
    if original_path.exists():
        original = original_hourly_prices(original_path)
        frame["actual_as_originally_posted"] = frame.delivery_start_utc.map(original)
        matched = test & evening & frame.actual_as_originally_posted.notna()
        original_panel = frame.assign(actual=frame.actual_as_originally_posted)
        results.extend(score(original_panel, name, matched, "evening_original_labels")
                       for name in (CONTROL, CHALLENGER))
    pd.DataFrame(results).to_csv(output / "metrics.csv", index=False)
    daily = paired_days(frame.loc[test & evening])
    daily.to_csv(output / "evening_by_day.csv", index=False)
    columns = ["delivery_start_utc", "issue_at_utc", "actual", "adequacy_posted_at", "adequacy_docid",
               "vintage_posted_at_utc", "vintage_docid", *ADEQUACY, *change,
               *BASELINES, *[name for name, _, _ in options], CHALLENGER]
    if original_path.exists():
        columns.insert(3, "actual_as_originally_posted")
    frame.loc[test, columns].to_csv(output / "predictions.csv", index=False)
    (output / "contract.json").write_text(json.dumps({
        "forecast_issue": "09:00 America/Chicago, day before delivery",
        "target": "Hourly North Hub real-time settlement, USD/MWh",
        "fit": {"hours": int(train.sum()), "evening_hours": int((train & evening).sum()),
                "first_delivery": str(frame.loc[train, "delivery_start_utc"].min()),
                "last_delivery": str(frame.loc[train, "delivery_start_utc"].max())},
        "test": {"hours": int(test.sum()), "evening_hours": int((test & evening).sum()),
                 "first_issue": str(first_issue), "last_delivery": str(frame.loc[test, "delivery_start_utc"].max())},
        "evening": "19:00 through 21:59 Central; 22:00 excluded",
        "definition": "Quantile regression on six-week median forecast errors, q=.60, L1 alpha=.01, 2x evening weight",
        "controls": {"outside_evening": CONTROL, "no_adequacy": "six_week_median"},
        "selection": "Candidate family and parameters examined on this already viewed replay; no new blind test",
        "timing": "Original adequacy vintages. Final historical settlements proxy original price vintages.",
        "battery": "Published system-wide capacity inputs, with no direct battery state-of-charge input.",
    }, indent=2) + "\n")
    print(pd.DataFrame(results).loc[lambda f: f.window.eq("19_to_22_central")].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operating", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--documents", type=Path)
    parser.add_argument("--rt-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.documents:
        build_revision_ledger(pd.read_parquet(args.operating), args.documents).to_parquet(
            args.ledger, index=False)
    run(args.operating, args.ledger, args.rt_cache, args.output)
