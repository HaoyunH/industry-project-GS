"""Freeze and score the original statewide and North Hub revision rules prospectively."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import time

import pandas as pd
import requests

from . import rt15_forward_basis as basis
from .http import session
from .rt15_battery_shadow import sleep_until
from .rt15_experiment import score
from .rt15_fundamentals import LIST, download, listing
from .rt15_geography_shadow import GRACE, sha
from .rt_dispatch import QUARTER

REPORT = 13222
START_FIELD = "issue_at_utc"
COMPARISONS = ("latest_dispatch", "stress_rule", "regional_reversal_rule",
               "combined_decay_and_adder", "combined_decay_csv_excludes_adder")


def rule_hashes():
    return {path.name: sha(path.read_bytes()) for path in (Path(__file__), Path(basis.__file__))}


def capture_system(folder, issue):
    with session() as client:
        response = client.get(LIST, params={"reportTypeId": REPORT}, timeout=12)
        response.raise_for_status()
    posted = folder / "listing.json"
    posted.write_bytes(response.content)
    docs = listing(REPORT, posted)
    docs = docs.loc[docs.posted.between(issue-QUARTER, issue)]
    raw = folder / "raw"
    raw.mkdir()
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda doc: download(doc, raw), docs.DocID))


def forecasts(market_folder, system_folder, issue):
    market = json.loads((market_folder / "forecast.json").read_text())
    if market[START_FIELD] is None or pd.Timestamp(market[START_FIELD]) != issue:
        raise ValueError("Market record does not match forecast issue")
    for name, stamp in market["source_metadata"].items():
        if name.endswith(("_posted", "_published")) and pd.Timestamp(stamp) > issue:
            raise ValueError("Market source after forecast cutoff")
    north = market_folder / "rtd_north.parquet"
    for doc_id, digest in pd.read_parquet(north)[["doc_id", "sha256"]].drop_duplicates().itertuples(index=False):
        if sha((market_folder / "rtd" / f"{doc_id}.zip").read_bytes()) != digest:
            raise ValueError("North outlook checksum mismatch")
    observed = pd.read_parquet(market_folder / "adders_signals.parquet")
    observed = observed.loc[observed.published_at_utc.le(issue)].sort_values("published_at_utc")
    if observed.empty:
        raise ValueError("No eligible observed system report")
    observed = observed.iloc[-1]
    if (observed.published_at_utc < issue-QUARTER
            or sha((market_folder / "adders" / f"{observed.document_id}.zip").read_bytes()) != observed.sha256):
        raise ValueError("Stale or changed observed system report")
    base = pd.DataFrame([{START_FIELD: issue, "SystemLambda": observed.SystemLambda, "RTRDPA": observed.RTRDPA,
                          "prior_stress_rule": market["predictions"]["stress_rule"]}])
    pairs = basis.combine(system_folder, [north])
    predictions = {key: market["predictions"][key] for key in COMPARISONS[:3]}
    clocks = {}
    for minutes in (0, 5):
        aligned = basis.as_of(base, pairs, receipt_delay=pd.Timedelta(minutes=minutes))
        info = {"paired_report": bool(len(aligned)), "two_revisions": False}
        variants = {key: predictions["stress_rule"] for key in COMPARISONS[3:]}
        if not aligned.empty:
            for name in ("previous", "current"):
                for key in ("eligible_at", "run_at", "system_post", "system_doc", "system_sha",
                            "north_post", "north_doc", "north_sha", "SystemLambda", "lmp", "RTRDPA"):
                    field = f"{name}_{key}"
                    if field in aligned and pd.notna(aligned[field].iloc[0]):
                        info[field] = aligned[field].iloc[0]
            info["two_revisions"] = bool(aligned.paired_revision.iloc[0])
            if not info["two_revisions"]:
                aligned = aligned.assign(previous_SystemLambda=float("nan"), previous_lmp=float("nan"),
                                         previous_north_minus_projected_system=float("nan"))
            for name, values in basis.component_candidates(aligned).items():
                if name in variants:
                    variants[name] = float(values.iloc[0])
        clocks[str(minutes)] = {"sources": info, "forecasts": predictions | variants}
    return market, clocks


def follow(market_root, output, first, through):
    output.mkdir(parents=True, exist_ok=True)
    freeze_path = output / "manifest.json"
    if freeze_path.exists():
        manifest = json.loads(freeze_path.read_text())
    else:
        manifest = {"frozen_at": pd.Timestamp.now(tz="UTC").isoformat(), "rule_sha256": rule_hashes(),
                    "comparisons": COMPARISONS, "receipt_buffers": [0, 5]}
        with freeze_path.open("x") as stream:
            json.dump(manifest, stream, indent=2)
    if manifest["rule_sha256"] != rule_hashes() or not pd.Timestamp(manifest["frozen_at"]) < first:
        raise ValueError("Freeze original rules before the first scheduled issue")
    print(f"Scheduled original-report comparisons from {first} through {through}", flush=True)
    for issue in pd.date_range(first, through, freq=QUARTER):
        folder = output / issue.strftime("%Y%m%dT%H%MZ")
        market_folder = market_root / "live" / folder.name
        sleep_until(issue)
        if pd.Timestamp.now(tz="UTC") > issue+GRACE:
            print(f"{issue} skipped after its live deadline", flush=True)
            continue
        try:
            with tempfile.TemporaryDirectory(dir=output) as staging:
                staged = Path(staging) / "sources"
                staged.mkdir()
                capture_system(staged, issue)
                while not (market_folder / "forecast.json").is_file() and pd.Timestamp.now(tz="UTC") < issue+GRACE:
                    time.sleep(1)
                market, clocks = forecasts(market_folder, staged, issue)
                now = pd.Timestamp.now(tz="UTC")
                if market["mode"] != "live" or not issue <= pd.Timestamp(market["generated_at_utc"]) <= now <= issue+GRACE:
                    raise ValueError("Forecast missed its live generation window")
                result = {START_FIELD: issue, "generated_at_utc": now, "run": "prospective",
                          "manifest_sha256": sha(freeze_path.read_bytes()),
                          "market_sha256": sha((market_folder / "forecast.json").read_bytes()), "clocks": clocks}
                (staged / "forecast.json").write_text(json.dumps(result, default=str, allow_nan=False, indent=2))
                staged.rename(folder)
                print(f"{issue} saved with paired revisions {[key for key, row in clocks.items() if row['sources']['two_revisions']]}", flush=True)
        except (OSError, ValueError, requests.RequestException) as err:
            print(f"{issue} original-report forecast unavailable: {err}", flush=True)


def results(market_root, output):
    freeze_path = output / "manifest.json"
    manifest = json.loads(freeze_path.read_text())
    if manifest["rule_sha256"] != rule_hashes():
        raise ValueError("Frozen forecast code changed")
    cut = pd.Timestamp(manifest["frozen_at"])
    manifest_sha = sha(freeze_path.read_bytes())
    settlements = market_root / "settlements"
    actual = pd.read_csv(settlements / "original_publications.csv", dtype={"document_id": str},
                         parse_dates=["delivery_start_utc", "published_at_utc"])
    actual = actual.sort_values("published_at_utc").drop_duplicates("delivery_start_utc").set_index("delivery_start_utc")
    predictions = []
    for file in sorted(output.glob("*/forecast.json")):
        entry = json.loads(file.read_text())
        issue, generated = (pd.Timestamp(entry[field]) for field in (START_FIELD, "generated_at_utc"))
        market_folder = market_root / "live" / file.parent.name
        if (entry["manifest_sha256"] != manifest_sha or not cut < issue <= generated <= issue+GRACE
                or entry["market_sha256"] != sha((market_folder / "forecast.json").read_bytes())):
            raise ValueError("Invalid prospective forecast")
        for minutes, run in entry["clocks"].items():
            sources = run["sources"]
            for name in ("current", "previous"):
                if name+"_eligible_at" not in sources:
                    continue
                system = file.parent / "raw" / f"{sources[name+'_system_doc']}.zip"
                north = market_folder / "rtd" / f"{sources[name+'_north_doc']}.zip"
                if (pd.Timestamp(sources[name+"_eligible_at"]) > issue-pd.Timedelta(minutes=int(minutes))
                        or sha(system.read_bytes()) != sources[name+"_system_sha"]
                        or sha(north.read_bytes()) != sources[name+"_north_sha"]):
                    raise ValueError("Prospective paired input failed its source audit")
            quote = actual.loc[issue] if issue in actual.index else None
            if quote is not None and (quote.published_at_utc < issue+QUARTER or quote.published_at_utc <= generated
                                     or sha((settlements / "raw" / f"{quote.document_id}.zip").read_bytes()) != quote.sha256):
                raise ValueError("Invalid prospective settlement")
            predictions.append({START_FIELD: issue, "minutes": int(minutes), "paired": sources["paired_report"],
                                "revised": sources["two_revisions"], "actual": None if quote is None else quote.price,
                                **run["forecasts"]})
    data = pd.DataFrame(predictions, columns=[START_FIELD, "minutes", "paired", "revised", "actual", *COMPARISONS])
    data.to_csv(output / "prospective_coverage.csv", index=False)
    rows = []
    for minutes, frame in data.dropna(subset=["actual", *COMPARISONS]).groupby("minutes"):
        for name in COMPARISONS:
            rows.append({"minutes": minutes, "model": name, **score(frame.actual.to_numpy(), frame[name].to_numpy())})
    pd.DataFrame(rows, columns=["minutes", "model", "n", "mae", "bias", "rmse", "above_200_count",
                               "above_200_mae", "above_200_detected", "above_200_false_alerts"]).to_csv(
        output / "prospective_metrics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--window", nargs=2, metavar=("FIRST", "LAST"))
    mode.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.score:
        results(args.market_root, args.output)
    else:
        follow(args.market_root, args.output, *(pd.Timestamp(value).tz_convert("UTC") for value in args.window))
