"""Freeze battery models and issue separate forecasts from the live market recorder."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

from .rt15_battery_live_ablation import FEATURES
from .rt15_experiment import score
from .rt15_geography_shadow import GRACE, sha
from .rt_dispatch import QUARTER

MODELS = ("market", "market_and_battery_net", "market_and_battery_yesterday")
BASELINE = "latest_dispatch"


def freeze(source, output):
    output.mkdir(parents=True, exist_ok=True)
    files = {name: (source / f"{name}.joblib.gz").read_bytes() for name in MODELS}
    freeze_time = pd.Timestamp.now(tz="UTC")
    spec = {"frozen_at_utc": freeze_time.isoformat(), "recipe_sha256": sha(Path(__file__).read_bytes()), "models": {}}
    for name, raw in files.items():
        payload = joblib.load(BytesIO(raw))
        if (payload["features"] != FEATURES[name]
                or pd.Timestamp(payload["latest_training_settlement_posted"]) > pd.Timestamp(payload["cutoff"])
                or pd.Timestamp(payload["cutoff"]) > freeze_time):
            raise ValueError(f"Invalid training information for {name}")
        spec["models"][name] = {"filename": f"{name}.joblib.gz", "sha256": sha(raw),
                               "features": payload["features"], "cutoff": payload["cutoff"].isoformat(),
                               "latest_training_settlement_posted": payload["latest_training_settlement_posted"].isoformat()}
    if (output / "manifest.json").exists():
        raise FileExistsError(output / "manifest.json")
    for name, raw in files.items():
        (output / spec["models"][name]["filename"]).write_bytes(raw)
    with (output / "manifest.json").open("x") as stream:
        json.dump(spec, stream, indent=2)


def load_models(output):
    blob = (output / "manifest.json").read_bytes()
    spec = json.loads(blob)
    if spec["recipe_sha256"] != sha(Path(__file__).read_bytes()) or set(spec["models"]) != set(MODELS):
        raise ValueError("Frozen battery forecast recipe changed")
    models = {}
    for name, entry in spec["models"].items():
        raw = (output / entry["filename"]).read_bytes()
        if sha(raw) != entry["sha256"] or entry["features"] != FEATURES[name]:
            raise ValueError(f"Frozen battery model changed: {name}")
        models[name] = joblib.load(BytesIO(raw))
    return pd.Timestamp(spec["frozen_at_utc"]), sha(blob), models


def inputs(market_record, issue):
    data = market_record["market"]
    if any(pd.Timestamp(value) > issue for field, value in market_record["source_metadata"].items()
           if field.endswith(("_posted", "_published"))):
        raise ValueError("Post-cutoff market data in the recorded forecast")
    values = {"lookahead_gap": data["north_rtd"]-data["north_sced"], "basis_sced": data["basis_sced"],
              "system_gap": data["SystemLambda"]-data["north_sced"]}
    battery = market_record.get("battery_observation", {})
    if battery:
        seen = pd.Timestamp(battery["battery_seen_at"])
        measured = pd.Timestamp(battery["battery_measurement_at"])
        if not issue-QUARTER <= measured <= seen <= issue:
            raise ValueError("Stale or post-cutoff battery data in the recorded forecast")
        for field in ("battery_net_mw", "battery_net_24h_earlier_mw"):
            value = battery.get(field)
            if value is not None and np.isfinite(value):
                values[field] = value
    return values, battery


def issue_forecast(source, output, issue, frozen_at, model_hash, models):
    base = source / "live" / issue.strftime("%Y%m%dT%H%MZ") / "forecast.json"
    blob = base.read_bytes()
    raw = json.loads(blob)
    produced = pd.Timestamp(raw["generated_at_utc"])
    if (raw["mode"] != "live" or pd.Timestamp(raw["issue_at_utc"]) != issue
            or not frozen_at < issue <= produced <= issue + GRACE):
        raise ValueError("Base record is outside its eligible frozen live window")
    values, battery = inputs(raw, issue)
    if battery:
        capture_time = pd.Timestamp(battery["battery_seen_at"])
        capture = source / "battery" / capture_time.strftime("%Y%m%dT%H%M%S%fZ") / "dashboard.json"
        if sha(capture.read_bytes()) != battery["battery_sha256"]:
            raise ValueError("Live battery capture checksum changed")
    dispatch = raw["predictions"][BASELINE]
    predictions = {BASELINE: dispatch}
    for name, fit in models.items():
        columns = fit["features"]
        if set(columns).issubset(values) and np.isfinite([values[column] for column in columns]).all():
            predictions[name] = float(dispatch + fit["model"].predict(pd.DataFrame([values])[columns])[0])
    now = pd.Timestamp.now(tz="UTC")
    if not produced <= now <= issue+GRACE:
        raise ValueError("Battery forecast missed its live generation window")
    battery_provenance = {key: battery[key] for key in ("battery_seen_at", "battery_measurement_at", "battery_sha256")
                          if key in battery}
    record = {"issue_at_utc": issue.isoformat(), "generated_at_utc": now.isoformat(), "manifest_sha256": model_hash,
              "market_record_sha256": sha(blob), "battery": battery_provenance, "features": values, "predictions": predictions}
    output.mkdir(parents=True, exist_ok=True)
    with (output / f"{issue:%Y%m%dT%H%MZ}.json").open("x") as stream:
        json.dump(record, stream, allow_nan=False, indent=2)
    print(f"{issue} recorded {len(predictions)} battery-study forecasts", flush=True)


def follow(source, output, through):
    frozen_at, model_hash, models = load_models(output)
    first = max(frozen_at, pd.Timestamp.now(tz="UTC")).ceil("15min")
    for issue in pd.date_range(first, through, freq=QUARTER):
        path = source / "live" / issue.strftime("%Y%m%dT%H%MZ") / "forecast.json"
        while not path.is_file() and pd.Timestamp.now(tz="UTC") < issue+GRACE:
            time.sleep(1 if pd.Timestamp.now(tz="UTC") >= issue else 10)
        if not path.is_file():
            print(f"{issue} base market forecast unavailable by deadline", flush=True)
            continue
        try:
            issue_forecast(source, output / "forecasts", issue, frozen_at, model_hash, models)
        except (ValueError, FileExistsError, OSError) as error:
            print(f"{issue} battery forecast unavailable: {error}", flush=True)


def results(source, output):
    frozen_at, model_hash, _ = load_models(output)
    raw = pd.read_csv(source / "settlements" / "original_publications.csv", dtype={"document_id": str},
                      parse_dates=["delivery_start_utc", "published_at_utc"])
    raw = raw.sort_values("published_at_utc").drop_duplicates("delivery_start_utc").set_index("delivery_start_utc")
    scored, recorded = [], []
    for file in sorted((output / "forecasts").glob("*.json")):
        row = json.loads(file.read_text())
        issue, generated = (pd.Timestamp(row[key]) for key in ("issue_at_utc", "generated_at_utc"))
        market = source / "live" / issue.strftime("%Y%m%dT%H%MZ") / "forecast.json"
        if (row["manifest_sha256"] != model_hash or not frozen_at < issue <= generated <= issue+GRACE
                or row["market_record_sha256"] != sha(market.read_bytes())):
            raise ValueError(f"Mixed, changed or ineligible prospective forecast: {file}")
        recorded.append(issue)
        if issue not in raw.index:
            continue
        actual = raw.loc[issue]
        settlement = source / "settlements" / "raw" / f"{actual.document_id}.zip"
        if generated >= actual.published_at_utc or issue+QUARTER > actual.published_at_utc or sha(settlement.read_bytes()) != actual.sha256:
            raise ValueError(f"Invalid prospective settlement for {issue}")
        scored.append({"issue_at_utc": issue, "generated_at_utc": generated, "actual_posted_at": actual.published_at_utc,
                       "actual": actual.price, "settlement_sha256": actual.sha256, **row["predictions"]})
    names = [BASELINE, *MODELS]
    data = pd.DataFrame(scored).reindex(columns=["issue_at_utc", "generated_at_utc", "actual_posted_at", "actual",
                                                "settlement_sha256", *names])
    same = data.dropna(subset=names)
    data.to_csv(output / "settled.csv", index=False)
    pd.DataFrame([{"recorded": len(recorded), "settled": len(data), "matched": len(same),
                   "matched_above_200": same.actual.gt(200).sum()}]).to_csv(output / "coverage.csv", index=False)
    metrics = [{"model": name, **score(same.actual.to_numpy(), same[name].to_numpy())} for name in names if len(same)]
    pd.DataFrame(metrics, columns=["model", "n", "mae", "bias", "rmse", "above_200_count", "above_200_mae",
                                   "above_200_detected", "above_200_false_alerts"]).to_csv(output / "metrics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--through")
    mode.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        freeze(args.source, args.output)
    elif args.through:
        follow(args.source, args.output, pd.Timestamp(args.through).tz_convert("UTC"))
    else:
        results(args.source, args.output)
