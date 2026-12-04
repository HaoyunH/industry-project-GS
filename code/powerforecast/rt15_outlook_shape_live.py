"""Save fixed North Hub outlook-shape candidates before settlement, then score them."""

import argparse
import json
from pathlib import Path
import time

import pandas as pd

from . import rt15_outlook_shape as shape
from . import rt15_forward_holdout as holdout
from . import rt15_reversal_confirmation as confirmation
from . import rt15_revision_magnitude as magnitude
from .rt15_battery_shadow import sleep_until
from .rt15_experiment import score
from .rt15_geography_shadow import GRACE, sha
from .rt_dispatch import QUARTER

MODELS = ("dispatch", "capped_agreement", "declining_curve", "declining_and_revised", "full_confirmed_curve")
BUFFERS = (0, 5)
STAMPS = "issue_at_utc", "generated_at_utc"


def rule_hashes():
    paths = [__file__, shape.__file__, holdout.__file__, confirmation.__file__, magnitude.__file__]
    return {Path(path).name: sha(Path(path).read_bytes()) for path in paths}


def load_market(folder, issue):
    record = json.loads((folder/"forecast.json").read_text())
    generated = pd.Timestamp(record["generated_at_utc"])
    if (record["mode"] != "live" or pd.Timestamp(record[STAMPS[0]]) != issue
            or not issue <= generated <= issue+GRACE):
        raise ValueError("Market inputs were not recorded in the live window")
    inputs = {}
    for feed in ("sced", "rtd"):
        frame = pd.read_parquet(folder/f"{feed}_north.parquet")
        for doc, digest in frame[["doc_id", "sha256"]].drop_duplicates().itertuples(index=False):
            if sha((folder/feed/f"{doc}.zip").read_bytes()) != digest:
                raise ValueError("Market input checksum mismatch")
        if not (frame.run.le(frame.published) & frame.published.le(issue)).all():
            raise ValueError("Invalid market publication times")
        inputs[feed] = frame
    return inputs, generated


def market_inputs(folder, issue):
    inputs, generated = load_market(folder, issue)
    dispatch = inputs["sced"].loc[inputs["sced"].run.ge(issue-QUARTER)].sort_values(["run", "published"])
    outlook = confirmation.direct_outlook([folder/"rtd_north.parquet"])
    outlook = outlook.loc[outlook[holdout.PUBLISHED].ge(issue-QUARTER)]
    clocks = {}
    for delay in BUFFERS:
        deadline = issue-pd.Timedelta(minutes=delay)
        ticks = dispatch.loc[dispatch.published.le(deadline)]
        if ticks.empty:
            continue
        tick = ticks.iloc[-1]
        vintages = holdout.outlook_runs(outlook, deadline, holdout.PUBLISHED, ["HB_NORTH"], target_start=issue)
        versions, sources = [], []
        for run, post, _, quotes, reports in vintages:
            versions.append(quotes.HB_NORTH.to_numpy())
            sources.append({"run": str(run), "published": str(post),
                            "docs": reports.doc_id.unique().tolist(), "sha256": reports.batch_sha256.unique().tolist(),
                            "quotes": versions[-1].tolist()})
        latest = versions[-1] if versions else None
        previous = versions[0] if len(versions) == 2 else None
        if latest is None:
            first = middle = last = revision = float("nan")
        else:
            first, middle, last = latest
            revision = float("nan") if previous is None else latest.mean()-previous.mean()
        features = shape.curve_features(*(pd.Series([x]) for x in (tick.lmp, first, middle, last, revision)))
        base = magnitude.corrections(tick.lmp, latest, previous)
        features["capped_agreement"] = base["capped_agreement"]
        models = {"dispatch": float(tick.lmp), "capped_agreement": float(base["capped_agreement"])}
        for name, weight, gate in (("declining_curve", .5, "curve_declines"),
                                   ("declining_and_revised", .5, "revision_confirms"),
                                   ("full_confirmed_curve", 1., "revision_confirms")):
            models[name] = float(shape.blend(features, weight, features[gate]).iloc[0])
        clocks[str(delay)] = {"dispatch": {"published": str(tick.published), "run": str(tick.run),
                                           "doc": str(tick.doc_id), "sha256": tick.sha256},
                              "versions": sources, "confirmed": bool(features.revision_confirms.iloc[0]),
                              "forecasts": models}
    return clocks, generated


def follow(market_root, output, first, through):
    if first != first.floor("15min") or through != through.floor("15min") or through < first:
        raise ValueError("Provide a chronological window with quarter boundaries")
    output.mkdir(parents=True, exist_ok=True)
    freeze = output/"manifest.json"
    manifest = {"frozen_at": pd.Timestamp.now(tz="UTC").isoformat(), "sha256": rule_hashes(),
                "models": list(MODELS), "publication_buffers_minutes": list(BUFFERS)}
    if freeze.exists():
        manifest = json.loads(freeze.read_text())
    else:
        with freeze.open("x") as stream:
            json.dump(manifest, stream, indent=2)
    if not pd.Timestamp(manifest["frozen_at"]) < first or manifest["sha256"] != rule_hashes():
        raise ValueError("Freeze forecast code before the first issue")
    fingerprint = sha(freeze.read_bytes())
    print(f"Scheduled outlook shape from {first} through {through}", flush=True)
    for issue in pd.date_range(first, through, freq=QUARTER):
        sleep_until(issue)
        key = issue.strftime("%Y%m%dT%H%MZ")
        market = market_root/"live"/key
        prediction = output/f"{key}.json"
        if prediction.exists():
            continue
        while not (market/"forecast.json").is_file() and pd.Timestamp.now(tz="UTC") <= issue+GRACE:
            time.sleep(.5)
        try:
            if pd.Timestamp.now(tz="UTC") > issue+GRACE:
                raise ValueError("Market snapshot missed deadline")
            clocks, market_time = market_inputs(market, issue)
            now = pd.Timestamp.now(tz="UTC")
            if not market_time <= now <= issue+GRACE or not clocks:
                raise ValueError("No timely verified forecast")
            entry = dict(zip(STAMPS, (issue, now))) | {
                "clocks": clocks, "manifest_sha256": fingerprint,
                "market_sha256": sha((market/"forecast.json").read_bytes()),
            }
            staging = output/f"{key}.tmp"
            staging.write_text(json.dumps(entry, default=str, allow_nan=False))
            staging.rename(prediction)
            print(f"{issue} saved on buffers {list(clocks)}", flush=True)
        except (OSError, ValueError) as exc:
            print(f"{issue} skipped: {exc}", flush=True)


def results(market_root, output):
    freeze = output/"manifest.json"
    manifest = json.loads(freeze.read_text())
    if manifest["sha256"] != rule_hashes():
        raise ValueError("Frozen rule code changed")
    root = market_root/"settlements"
    labels = pd.read_csv(root/"original_publications.csv", dtype={"document_id": str},
                         parse_dates=["delivery_start_utc", "published_at_utc"])
    labels = labels.sort_values("published_at_utc").drop_duplicates("delivery_start_utc").set_index("delivery_start_utc")
    rows = []
    for path in sorted(output.glob("????????T????Z.json")):
        record = json.loads(path.read_text())
        issue, generated = (pd.Timestamp(record[key]) for key in STAMPS)
        market = market_root/"live"/path.stem
        clocks, market_time = market_inputs(market, issue)
        if (record["manifest_sha256"] != sha(freeze.read_bytes())
                or record["market_sha256"] != sha((market/"forecast.json").read_bytes())
                or record["clocks"] != clocks
                or not pd.Timestamp(manifest["frozen_at"]) < issue <= market_time <= generated <= issue+GRACE):
            raise ValueError("Prospective forecast failed its audit")
        actual = labels.loc[issue] if issue in labels.index else None
        if actual is not None and (actual.published_at_utc < issue+QUARTER or actual.published_at_utc <= generated
                                   or sha((root/"raw"/f"{actual.document_id}.zip").read_bytes()) != actual.sha256):
            raise ValueError("Invalid settlement provenance")
        for delay, run in clocks.items():
            rows.append({"issue_at_utc": issue, "buffer": int(delay), "versions": len(run["versions"]),
                         "confirmed": run["confirmed"], "actual": None if actual is None else actual.price,
                         **run["forecasts"]})
    panel = pd.DataFrame(rows, columns=["issue_at_utc", "buffer", "versions", "confirmed", "actual", *MODELS])
    panel.to_csv(output/"prospective_coverage.csv", index=False)
    metrics = [{"buffer": buffer, "model": name, **score(frame.actual.to_numpy(), frame[name].to_numpy())}
               for buffer, frame in panel.dropna(subset=["actual"]).groupby("buffer") for name in MODELS]
    pd.DataFrame(metrics, columns=["buffer", "model", "n", "mae", "bias", "rmse", "above_200_count",
                                  "above_200_mae", "above_200_detected", "above_200_false_alerts"]).to_csv(
        output/"prospective_metrics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--window", nargs=2)
    mode.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.score:
        results(args.market_root, args.output)
    else:
        follow(args.market_root, args.output, *(pd.Timestamp(item).tz_convert("UTC") for item in args.window))
