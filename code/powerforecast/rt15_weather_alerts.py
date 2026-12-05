"""Replay public NWS warning revisions at ERCOT forecast cutoffs."""
import argparse
import json
from pathlib import Path

import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .rt15_constraints import BASE, GEOGRAPHY
from .rt15_experiment import score

HAZARDS = {
    "flood": {"Flood Warning", "Flood Advisory", "Flash Flood Warning", "Flood Watch",
              "Coastal Flood Warning", "Coastal Flood Advisory"},
    "convective": {"Severe Thunderstorm Warning", "Severe Thunderstorm Watch", "Tornado Warning",
                   "Tornado Watch"},
    "wind": {"Wind Advisory", "High Wind Warning", "High Wind Watch", "Extreme Wind Warning"},
    "fog": {"Dense Fog Advisory", "Freezing Fog Advisory"},
    "winter": {"Winter Storm Warning", "Winter Weather Advisory", "Ice Storm Warning",
               "Freeze Warning", "Hard Freeze Warning", "Blizzard Warning"},
}


def messages(paths):
    rows = {}
    group_of = {event: hazard for hazard, events in HAZARDS.items() for event in events}
    for path in paths:
        payload = json.loads(path.read_text())
        for feature in payload["features"]:
            row = feature["properties"]
            if row["status"] != "Actual" or row["event"] not in group_of:
                continue
            zones = tuple(code for code in row["geocode"].get("UGC", []) if code.startswith(("TXC", "TXZ")))
            if not zones:
                continue
            sent = pd.Timestamp(row["sent"]).tz_convert("UTC")
            stop = min(pd.Timestamp(row[key]).tz_convert("UTC") for key in ("expires", "ends") if row[key])
            rows[row["id"]] = {"id": row["id"], "sent_at_utc": sent, "stop_at_utc": stop,
                               "hazard": group_of[row["event"]], "event": row["event"],
                               "type": row["messageType"], "areas": row["areaDesc"],
                               "texas_zones": zones, "references": [r["identifier"] for r in row["references"]]}
    return sorted(rows.values(), key=lambda row: row["sent_at_utc"])


def at_issue(issues, rows):
    forecasts, active = [], {}
    remaining = iter(rows)
    pending = next(remaining, None)
    for issue in sorted(issues):
        while pending and pending["sent_at_utc"] <= issue:
            for superseded in pending["references"]:
                active.pop(superseded, None)
            if pending["type"] in ("Alert", "Update"):
                active[pending["id"]] = pending
            pending = next(remaining, None)
        active = {key: value for key, value in active.items() if value["stop_at_utc"] > issue}
        features = {"issue_at_utc": issue}
        for hazard in HAZARDS:
            matching = [m for m in active.values() if m["hazard"] == hazard]
            features[f"{hazard}_zones"] = len({zone for m in matching for zone in m["texas_zones"]})
            features[f"{hazard}_latest_notice"] = max((m["sent_at_utc"] for m in matching), default=pd.NaT)
            features[f"{hazard}_covered_areas"] = "|".join(sorted({m["areas"] for m in matching}))
        forecasts.append(features)
    return pd.DataFrame(forecasts)


def run(folder, market):
    paths = sorted(folder.glob("nws_tx_nov10_14*.json"))
    rows = messages(paths)
    if not rows:
        raise ValueError("Missing archived NWS alert messages")
    pd.DataFrame(rows).to_csv(folder / "alert_messages.csv", index=False)
    frame = pd.read_parquet(market).sort_values("issue_at_utc")
    frame = frame.merge(at_issue(frame.issue_at_utc, rows), on="issue_at_utc", validate="one_to_one")
    frame["sced_move"] = frame.sced_last - frame.sced_mean
    weather = [f"{name}_zones" for name in HAZARDS]
    base = BASE + GEOGRAPHY
    rows, predictions = [], []
    for split, day, days in [("spike_day", "2026-11-11", 1), ("quiet", "2026-11-12", 3)]:
        start = pd.Timestamp(day, tz="America/Chicago").tz_convert("UTC")
        train = frame.loc[frame.issue_at_utc.lt(start) & frame.actual_published_at.le(start)]
        test = frame.loc[frame.issue_at_utc.ge(start) & frame.issue_at_utc.lt(start + pd.Timedelta(days=days))]
        actual = test.actual.to_numpy()
        estimates = {}
        for suffix, columns in (("market", base), ("market_and_alerts", base + weather)):
            for family, model in (
                ("median_linear", make_pipeline(StandardScaler(), QuantileRegressor(alpha=.03))),
                ("lightgbm", LGBMRegressor(objective="quantile", alpha=.5, n_estimators=60,
                                           num_leaves=7, min_child_samples=8, verbosity=-1,
                                           n_jobs=1, random_state=2026)),
            ):
                model.fit(train[columns], train.actual - train.sced_last)
                name = f"{family}_{suffix}"
                estimates[name] = test.sced_last + model.predict(test[columns])
                rows.append({"split": split, "model": name, "n_train": len(train),
                             **score(actual, estimates[name].to_numpy())})
        columns = ["issue_at_utc", "actual", *[c for c in frame if c.startswith(tuple(HAZARDS))]]
        predictions.append(test[columns].assign(split=split, **estimates))
    pd.DataFrame(rows).to_csv(folder / "alert_metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(folder / "alert_predictions.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--market", type=Path, required=True)
    args = parser.parse_args()
    run(args.folder, args.market)
