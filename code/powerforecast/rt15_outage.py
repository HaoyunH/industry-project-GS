"""Test original regional outage schedules and record live outage vintages."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile

import joblib
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .http import session
from .outages import normalize, attach_outages
from .rt15_experiment import score
from .rt15_fundamentals import download, listing
from .rt15_renewable_ramps import BASE_CURRENT, RESERVE
from .rt15_sequence_research import event_phases

DASHBOARD = "https://www.ercot.com/api/1/services/read/dashboards/generation-outages.json"
OUTAGES = ["outage_resource_mw", "outage_resource_north_mw", "outage_resource_houston_mw",
           "outage_resource_south_mw", "outage_renewable_mw", "outage_renewable_north_mw"]
REVISIONS = [f"{name}_revision" for name in OUTAGES]


def capture_dashboard(output):
    with session() as client:
        response = client.get(DASHBOARD, timeout=12)
        response.raise_for_status()
        raw = response.content
        seen = pd.Timestamp.now(tz="UTC").as_unit("ns")
    payload = json.loads(raw)
    updated = pd.Timestamp(payload["lastUpdated"]).tz_convert("UTC")
    if updated > seen:
        raise ValueError("Dashboard timestamp is later than capture")
    rows = []
    for entry in payload["current"].values():
        measured = pd.Timestamp(entry["deliveryTime"]).tz_convert("UTC")
        if measured <= updated:
            rows.append({"measured_at_utc": measured, "dashboard_updated_at_utc": updated,
                         "first_observed_in_capture_at_utc": seen,
                         **{f"{kind.lower()}_{state}_mw": entry[kind][state]
                            for kind in ("Combined", "Dispatchable", "Renewable")
                            for state in ("planned", "unplanned")}})
    if not rows:
        raise ValueError("No observations in the current outage snapshot")
    output.mkdir(parents=True, exist_ok=True)
    destination = output / seen.strftime("%Y%m%dT%H%M%S%fZ")
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp) / "capture"
        stage.mkdir()
        (stage / "dashboard.json").write_bytes(raw)
        (stage / "source.json").write_text(json.dumps({
            "source": DASHBOARD, "sha256": hashlib.sha256(raw).hexdigest(),
            "captured_at_utc": seen.isoformat(), "dashboard_updated_at_utc": updated.isoformat(),
        }, indent=2) + "\n")
        pd.DataFrame(rows).sort_values("measured_at_utc").to_csv(stage / "current_as_observed.csv", index=False)
        stage.rename(destination)
    return destination


def collect(market, folder):
    times = pd.read_parquet(market, columns=["issue_at_utc"]).issue_at_utc
    docs = listing(13103, folder / "listing.json")
    docs = docs.loc[docs.posted.between(times.min() - pd.Timedelta(hours=6), times.max())]
    if docs.empty:
        raise ValueError("No retained ERCOT outage schedule reports for market panel")
    cache = folder / "raw"
    cache.mkdir(parents=True, exist_ok=True)

    def decode(doc):
        blob = download(doc.DocID, cache)
        return normalize(blob, doc.posted, doc.DocID).assign(
            outage_sha256=hashlib.sha256(blob).hexdigest())

    with ThreadPoolExecutor(max_workers=3) as pool:
        ledger = pd.concat(pool.map(decode, docs.itertuples(index=False)), ignore_index=True)
    ledger.to_parquet(folder / "outage_vintages.parquet", index=False)
    print(f"Decoded {len(docs)} original outage schedules", flush=True)


def attach(frame, ledger):
    data = attach_outages(frame.assign(delivery_start_utc=frame.issue_at_utc.dt.floor("h")), ledger)
    prior = data[["delivery_start_utc", "outage_published_at_utc", *OUTAGES]].rename(
        columns={"outage_published_at_utc": "latest_outage_at"}).dropna(subset=["latest_outage_at"])
    right = ledger[["delivery_start_utc", "outage_published_at_utc", *OUTAGES]].copy()
    dates = ["delivery_start_utc", "outage_published_at_utc"]
    right[dates] = right[dates].astype("datetime64[ns, UTC]")
    right = right.rename(columns={name: f"{name}_previous" for name in OUTAGES})
    revision = pd.merge_asof(
        prior.assign(row=prior.index).sort_values("latest_outage_at"),
        right.sort_values("outage_published_at_utc"),
        left_on="latest_outage_at", right_on="outage_published_at_utc", by="delivery_start_utc",
        allow_exact_matches=False, direction="backward", tolerance=pd.Timedelta(hours=3),
    ).set_index("row")
    data["previous_outage_at"] = revision.outage_published_at_utc
    for feature in OUTAGES:
        data[f"{feature}_revision"] = revision[feature] - revision[f"{feature}_previous"]
    return data


def evaluate(frame, folder):
    spike = pd.Timestamp("2026-11-11T06:00Z")
    quiet = spike + pd.Timedelta(days=1)
    later = quiet + pd.Timedelta(days=3)
    base = BASE_CURRENT + RESERVE
    variants = {"market_and_physical": base, "with_outages": base + OUTAGES,
                "with_outage_revisions": base + OUTAGES + REVISIONS}
    complete = frame[base + OUTAGES + REVISIONS].notna().all(axis=1)
    metrics, predictions, models = [], [], {}
    for split, cutoff, mask in (
        ("spike_day", spike, frame.issue_at_utc.ge(spike) & frame.issue_at_utc.lt(quiet)),
        ("quiet", quiet, frame.issue_at_utc.ge(quiet) & frame.issue_at_utc.lt(later)),
        ("later_no_refit", quiet, frame.issue_at_utc.ge(later)),
    ):
        train = frame.loc[complete & frame.issue_at_utc.lt(cutoff) & frame.actual_published_at.le(cutoff)]
        test = frame.loc[complete & mask].copy()
        estimates = {"latest_dispatch": test.sced_last, "stress_rule": test.stress_guided_rtd_with_ramp}
        for variant, columns in variants.items():
            for family, model in (
                ("median_linear", make_pipeline(StandardScaler(), QuantileRegressor(alpha=.03))),
                ("lightgbm", LGBMRegressor(objective="quantile", alpha=.5, n_estimators=60,
                                           num_leaves=7, min_child_samples=8, verbosity=-1,
                                           n_jobs=1, random_state=2026)),
            ):
                name = f"{family}_{variant}"
                if split == "later_no_refit":
                    model = models[name]
                else:
                    model.fit(train[columns], train.actual - train.sced_last)
                if split == "quiet":
                    models[name] = model
                    joblib.dump({"estimator": model, "features": columns, "anchor": "sced_last",
                                 "train_max_publication": str(train.actual_published_at.max())},
                                folder / f"{name}.joblib.gz", compress=3)
                estimates[name] = test.sced_last + model.predict(test[columns])
        pred = test.assign(split=split, **estimates)
        fields = ["issue_at_utc", "actual", "split", "outage_published_at_utc", "previous_outage_at",
                  "outage_document_id", "outage_sha256", *OUTAGES, *REVISIONS, *estimates]
        predictions.append(pred[fields])
        periods = {"all": pd.Series(True, index=test.index)}
        if split == "spike_day":
            periods.update(event_phases(test))
        for phase, keep in periods.items():
            for model in estimates:
                metrics.append({"split": split, "phase": phase, "model": model, "n_train": len(train),
                                "n_total_split": int(mask.sum()),
                                **score(pred.loc[keep, "actual"].to_numpy(), pred.loc[keep, model].to_numpy())})
    pd.DataFrame(metrics).to_csv(folder / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(folder / "predictions.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("capture", "collect", "evaluate"))
    parser.add_argument("--market", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "capture":
        print(capture_dashboard(args.output))
    elif args.market is None:
        parser.error("--market is required for collect and evaluate")
    elif args.action == "collect":
        collect(args.market, args.output)
    else:
        data = attach(pd.read_parquet(args.market), pd.read_parquet(args.output / "outage_vintages.parquet"))
        data.to_parquet(args.output / "admitted_inputs.parquet", index=False)
        evaluate(data, args.output)
