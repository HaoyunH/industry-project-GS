"""Record frozen four-hub reversal forecasts locally before price observation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from . import rt15_geography
from .http import session
from .rt15_battery import attach, snapshot
from .rt15_curve_shadow import curve_forecast
from .rt15_data import collect
from .rt_dispatch import FIVE, QUARTER, fetch_reports
from .rt_grid_signals import capture

GRACE = pd.Timedelta(seconds=90)
DASHBOARD = "https://www.ercot.com/api/1/services/read/dashboards/energy-storage-resources.json"
MODELS = ["latest_dispatch", "stress_rule", "north_only_reversal_rule", "regional_reversal_rule"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def capture_battery(root):
    with session() as client:
        response = client.get(DASHBOARD, timeout=12)
        response.raise_for_status()
    seen = pd.Timestamp.now(tz="UTC")
    root.mkdir(parents=True, exist_ok=True)
    path = root / seen.strftime("%Y%m%dT%H%M%S%fZ")
    with tempfile.TemporaryDirectory(dir=root) as temp:
        staged = Path(temp) / "capture"
        staged.mkdir()
        (staged / "dashboard.json").write_bytes(response.content)
        (staged / "source.json").write_text(json.dumps({"source": DASHBOARD,
                                                       "captured_at_utc": seen.isoformat(),
                                                       "sha256": sha(response.content)}, indent=2))
        snapshot(staged)
        staged.rename(path)
    return path


def market_snapshot(folder, issue, *, curve=False):
    earliest = issue-7*FIVE if curve else issue
    cadence = FIVE if curve else QUARTER
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = [pool.submit(fetch_reports, folder, "sced", start=issue, end=issue+QUARTER),
                 pool.submit(fetch_reports, folder, "rtd", start=issue, end=issue+QUARTER, rtd_history=2),
                 pool.submit(capture, folder, "adders", start=earliest, end=issue+cadence, cadence=cadence)]
        settlement = (pool.submit(collect, issue-2*QUARTER, issue, folder/"curve_settlement", as_of=issue)
                      if curve else None)
        for task in tasks:
            task.result()
        if settlement:
            try:
                settlement.result()
            except (ValueError, OSError) as error:
                return str(error)
    return None


def forecast_snapshot(folder, issue):
    sced = rt15_geography.dispatch_ledger(folder).sort_index()
    outlook, metadata = rt15_geography.lookahead_ledger(folder, None)
    eligible_sced = sced.loc[sced.index <= issue]
    eligible_rtd = {t: view for t, view in outlook.items() if t <= issue}
    if len(eligible_sced) < 3 or not eligible_rtd:
        raise ValueError("Missing original dispatch or look-ahead reports")
    s_posted, r_posted = eligible_sced.index[-1], max(eligible_rtd)
    s = eligible_sced.iloc[-1]
    ends = [issue + step*FIVE for step in (1, 2, 3)]
    r = eligible_rtd[r_posted].reindex(ends)
    adders = pd.read_parquet(folder / "adders_signals.parquet")
    adders = adders.loc[adders.published_at_utc.le(issue)].sort_values("published_at_utc")
    if adders.empty or issue-adders.iloc[-1].published_at_utc > QUARTER:
        raise ValueError("Missing fresh published system lambda")
    signal = adders.iloc[-1]
    row = pd.DataFrame([{"issue_at_utc": issue, "sced_published": s_posted,
                         "rtd_published": r_posted, "sced_last": s.HB_NORTH,
                         "rtd_mean": r.north.mean()}])
    data = rt15_geography.align(row, eligible_sced, eligible_rtd, metadata)
    data["SystemLambda"] = signal.SystemLambda
    data["prior_stress_rule"] = data.north_sced + np.where(
        data.SystemLambda.ge(200),
        .25*(data.north_rtd-data.north_sced) + .5*data.north_sced_move.clip(lower=0), 0)
    point = data.iloc[0]
    predictions = {"latest_dispatch": point.north_sced, "stress_rule": point.prior_stress_rule,
                   "north_only_reversal_rule": rt15_geography.north_reversal(data).iloc[0],
                   "regional_reversal_rule": rt15_geography.regional_reversal(data).iloc[0]}
    metadata = {"sced_published": s_posted, "rtd_published": r_posted,
                "lambda_posted": signal.published_at_utc, "lambda_doc_id": str(signal.document_id),
                "lambda_sha256": signal.sha256}
    metadata.update(point[[key for key in point.index
                           if key.endswith(("_doc_id", "_sha256", "_posted"))]].dropna().to_dict())
    return {"predictions": predictions, "source_metadata": metadata,
            "market": point[["SystemLambda", "north_sced", "north_rtd", "peer_sced", "peer_rtd",
                             "basis_sced", "basis_rtd", "peer_rtd_revision", "basis_rtd_revision",
                             "north_rtd_revision", "revision_available"]].to_dict()}


def record(root, replay_issue=None, battery=None, *, live_issue=None, curve_manifest=None):
    start = pd.Timestamp.now(tz="UTC")
    if replay_issue is not None and live_issue is not None:
        raise ValueError("Choose either a replay issue or a live issue")
    requested = replay_issue if replay_issue is not None else live_issue
    issue = pd.Timestamp(requested).tz_convert("UTC") if requested is not None else start.floor("15min")
    if issue > start or issue != issue.floor("15min") or (not replay_issue and start-issue > GRACE):
        raise ValueError("Choose a historical quarter or run within 90 seconds of a live boundary")
    root.mkdir(parents=True, exist_ok=True)
    final = root / (("replays" if replay_issue else "live") + "/" + issue.strftime("%Y%m%dT%H%MZ"))
    if final.exists():
        raise FileExistsError(final)
    final.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=final.parent) as temp:
        staged = Path(temp) / "record"
        staged.mkdir()
        curve_error = (market_snapshot(staged, issue, curve=True) if curve_manifest
                       else market_snapshot(staged, issue))
        result = forecast_snapshot(staged, issue)
        if curve_manifest and not curve_error:
            try:
                estimates, provenance = curve_forecast(staged, issue, result["market"], curve_manifest)
            except (ValueError, OSError) as error:
                curve_error = str(error)
            else:
                result["predictions"].update(estimates)
                result["curve_provenance"] = provenance
        if curve_error:
            result["curve_unavailable"] = curve_error
        capture_files = [] if battery is None else list(battery.glob("**/source.json"))
        if capture_files:
            led = pd.concat([snapshot(path.parent) for path in capture_files], ignore_index=True)
            observed = attach([issue], led).iloc[0]
            if pd.notna(observed.battery_net_mw):
                result["battery_observation"] = observed.drop("issue_at_utc").to_dict()
        generated = pd.Timestamp.now(tz="UTC")
        if not replay_issue and generated-issue > GRACE:
            raise ValueError("The forecast missed its live deadline")
        result.update({"mode": "original_publication_replay" if replay_issue else "live",
                       "issue_at_utc": issue, "delivery_end_utc": issue+QUARTER,
                       "generated_at_utc": generated, "settlement_point": "HB_NORTH",
                       "rules_source_sha256": sha(Path(rt15_geography.__file__).read_bytes()),
                       "runner_source_sha256": sha(Path(__file__).read_bytes())})
        (staged / "forecast.json").write_text(json.dumps(result, default=str, indent=2) + "\n")
        staged.rename(final)
    print(final / "forecast.json", flush=True)


def settlement_audit(root, settlements):
    original = pd.read_csv(settlements, dtype={"document_id": str},
                           parse_dates=["delivery_start_utc", "published_at_utc"])
    original = original.sort_values("published_at_utc").drop_duplicates("delivery_start_utc").set_index(
        "delivery_start_utc")
    now = pd.Timestamp.now(tz="UTC")
    results = []
    for file in sorted(root.glob("*/*/forecast.json")):
        record = json.loads(file.read_text())
        issue = pd.Timestamp(record["issue_at_utc"])
        delivery_end = pd.Timestamp(record["delivery_end_utc"])
        generated = pd.Timestamp(record["generated_at_utc"])
        if delivery_end != issue+QUARTER or not issue <= generated <= now:
            raise ValueError("Invalid record timestamps")
        if record["mode"] == "live" and generated-issue > GRACE:
            raise ValueError("Live record missed deadline")
        for key, value in record["source_metadata"].items():
            if key.endswith("_posted") or key.endswith("_published"):
                if pd.Timestamp(value) > issue:
                    raise ValueError(f"Post-cutoff source in {file}")
        battery = record.get("battery_observation", {})
        if battery and not (issue - QUARTER <= pd.Timestamp(battery["battery_measurement_at"])
                            <= pd.Timestamp(battery["battery_seen_at"]) <= issue):
            raise ValueError("Battery observation was stale or unavailable at issue")
        paths = {"sced": "sced", "rtd": "rtd", "earlier_rtd": "rtd", "lambda": "adders"}
        metadata = record["source_metadata"]
        for key, source in paths.items():
            if key == "earlier_rtd" and f"{key}_doc_id" not in metadata:
                continue
            raw = file.parent / source / f"{metadata[f'{key}_doc_id']}.zip"
            if sha(raw.read_bytes()) != metadata[f"{key}_sha256"]:
                raise ValueError(f"Retained source hash differs for {raw}")
        for source in record.get("curve_provenance", {}).get("sources", []):
            if (pd.Timestamp(source["published"]) > issue
                    or sha((file.parent/source["file"]).read_bytes()) != source["sha256"]):
                raise ValueError("Frozen curve input failed cutoff or checksum audit")
        actual = original.loc[issue] if issue in original.index else None
        row = {"issue_at_utc": issue, "mode": record["mode"], "generated_at_utc": generated,
               "forecast_sha256": sha(file.read_bytes()),
               "battery_net_mw": battery.get("battery_net_mw"), "settlement_status": "pending",
               **record["predictions"]}
        if actual is not None and actual.published_at_utc <= now:
            if actual.published_at_utc < delivery_end or (
                    record["mode"] == "live" and actual.published_at_utc <= generated):
                raise ValueError("Settlement preceded live prediction or delivery end")
            source = settlements.parent / "raw" / f"{actual.document_id}.zip"
            if sha(source.read_bytes()) != actual.sha256:
                raise ValueError("Settlement source hash differs")
            row.update({"settlement_status": "settled", "actual": actual.price,
                        "actual_posted_at": actual.published_at_utc,
                        "actual_doc_id": actual.document_id, "actual_sha256": actual.sha256})
            row.update({f"{name}_abs_error": abs(actual.price-point)
                        for name, point in record["predictions"].items()})
        results.append(row)
    if not results:
        raise ValueError("No shadow forecast records")
    pd.DataFrame(results).to_csv(root / "settlement_audit.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("record", "battery", "settle"):
        commands.add_parser(command).add_argument("--output", type=Path, required=True)
    commands.choices["record"].add_argument("--replay-issue")
    commands.choices["record"].add_argument("--battery", type=Path)
    commands.choices["record"].add_argument("--curve-manifest", type=Path)
    commands.choices["settle"].add_argument("--settlements", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "battery":
        print(capture_battery(args.output), flush=True)
    elif args.command == "record":
        record(args.output, args.replay_issue, args.battery, curve_manifest=args.curve_manifest)
    else:
        settlement_audit(args.output, args.settlements)
