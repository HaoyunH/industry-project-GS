"""Freeze and evaluate independent, original-release Amistad forecasts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile

import pandas as pd
import requests

from . import rt15_amistad as market
from . import rt15_amistad_geography as geography
from . import rt_dispatch
from .paper_rt15_node_identity import scan
from .paper_rt15_reserve_tail import complete_events
from .rt15_battery_shadow import sleep_until
from .rt15_curve_results import closed_episodes
from .rt15_experiment import score
from .rt15_geography_shadow import GRACE, sha

ISSUE = "issue_at_utc"
BUFFERS = (0, 5)
MODELS = ("local_dispatch", "two_large_gaps", "west_hub_split_moves")


def rule_hashes():
    return {Path(p).name: sha(Path(p).read_bytes())
            for p in (__file__, market.__file__, geography.__file__, rt_dispatch.__file__)}


def values(report):
    points = [market.NODE, market.HUB, *geography.PEERS, geography.WEST]
    return {name: None if report[name].isna().any() else float(report[name].mean()) for name in points}


def market_inputs(folder, issue):
    points = (market.NODE, market.HUB, *geography.PEERS, geography.WEST)
    dispatch, outlook = (market.read_clocked([folder], feed, points) for feed in ("sced", "rtd"))
    records = {}
    ends = pd.date_range(issue+rt_dispatch.FIVE, periods=3, freq=rt_dispatch.FIVE)
    for buffer in BUFFERS:
        cutoff = issue-pd.Timedelta(minutes=buffer)
        ticks = dispatch.loc[dispatch.published.le(cutoff) & dispatch.run.ge(issue-rt_dispatch.QUARTER)]
        ticks = ticks.dropna(subset=[market.NODE, geography.WEST]).sort_values(["run", "published"])
        if ticks.empty:
            continue
        last = ticks.iloc[[-1]]
        snapshots = {"dispatch": last}
        forecasts = outlook.loc[outlook.published.between(issue-rt_dispatch.QUARTER, cutoff) & outlook.ending.isin(ends)]
        eligible = []
        for _, source in forecasts.groupby("doc_id", sort=False):
            upcoming = source.set_index("ending").reindex(ends)
            if upcoming[[market.NODE, geography.WEST]].notna().all().all():
                eligible.append(upcoming)
        if eligible:
            snapshots["latest"] = eligible[-1]
        if len(eligible) >= 2:
            snapshots["previous"] = eligible[-2]
        source_values = {key: values(report) for key, report in snapshots.items()}
        inputs = {}
        for key in ("dispatch", "latest", "previous"):
            available = source_values.get(key, dict.fromkeys(points))
            peers = [available[node] for node in geography.PEERS]
            inputs[f"local_peers_{key}"] = sum(peers)/2 if None not in peers else float("nan")
            inputs[f"west_hub_{key}"] = float("nan") if available[geography.WEST] is None else available[geography.WEST]
            local = {"dispatch": "local_dispatch", "latest": "local_outlook", "previous": "earlier_outlook"}[key]
            inputs[local] = float("nan") if available[market.NODE] is None else available[market.NODE]
        frame = pd.DataFrame([inputs])
        current = frame.local_outlook-frame.local_dispatch
        older = frame.earlier_outlook-frame.local_dispatch
        frame["two_large_gaps"] = frame.local_dispatch+.5*current.where(geography.same_direction(current, older, 50), 0.)
        prediction = geography.predict(frame).iloc[0]
        records[str(buffer)] = {
            "forecasts": {key: float(prediction[key]) for key in MODELS},
            "reports": {key: {"doc": str(report.doc_id.iloc[0]), "sha256": report.sha256.iloc[0],
                              "published": str(report.published.iloc[0]), "run": str(report.run.iloc[0]),
                              "means": source_values[key]} for key, report in snapshots.items()},
        }
    return records


def follow(output, start, through):
    output.mkdir(parents=True, exist_ok=True)
    path = output/"manifest.json"
    manifest = {"frozen_at": pd.Timestamp.now(tz="UTC").isoformat(), "sha256": rule_hashes(),
                "models": list(MODELS), "buffers_minutes": list(BUFFERS)}
    if path.exists():
        manifest = json.loads(path.read_text())
    else:
        with path.open("x") as file:
            json.dump(manifest, file, indent=2)
    if (not pd.Timestamp(manifest["frozen_at"]) < start <= through or manifest["sha256"] != rule_hashes()
            or start != start.floor("15min") or through != through.floor("15min")):
        raise ValueError("Freeze before the first scheduled forecast and use quarter boundaries")
    print(f"Scheduled Amistad forecasts from {start} through {through}", flush=True)
    for issue in pd.date_range(start, through, freq=rt_dispatch.QUARTER):
        sleep_until(issue)
        folder = output / issue.strftime("%Y%m%dT%H%MZ")
        if folder.exists():
            continue
        try:
            if pd.Timestamp.now(tz="UTC") > issue+GRACE:
                raise ValueError("Missed capture deadline")
            with tempfile.TemporaryDirectory(dir=output) as tmp:
                staged = Path(tmp)/"record"
                staged.mkdir()
                with ThreadPoolExecutor(max_workers=2) as pool:
                    pending = [pool.submit(rt_dispatch.fetch_reports, staged, feed, start=issue,
                                           end=issue+rt_dispatch.QUARTER, rtd_history=3) for feed in ("sced", "rtd")]
                    for future in pending:
                        future.result()
                predictions = market_inputs(staged, issue)
                now = pd.Timestamp.now(tz="UTC")
                if not predictions or now > issue+GRACE:
                    raise ValueError("No timely Amistad forecast")
                entry = {ISSUE: str(issue), "generated_at_utc": str(now), "forecasts": predictions,
                         "manifest_sha256": sha(path.read_bytes())}
                (staged/"forecast.json").write_text(json.dumps(entry, allow_nan=False, indent=2))
                staged.rename(folder)
                print(f"{issue} saved on buffers {list(predictions)}", flush=True)
        except (ValueError, OSError, requests.RequestException) as error:
            print(f"{issue} skipped: {error}", flush=True)


def results(output, settlements):
    path = output/"manifest.json"
    manifest = json.loads(path.read_text())
    if manifest["sha256"] != rule_hashes():
        raise ValueError("Frozen Amistad rules changed")
    blocks = [scan(root)[0] for root in settlements]
    settlement = pd.concat(blocks, ignore_index=True).loc[lambda x: x.point.eq(market.NODE)]
    settlement = settlement.sort_values("published_at_utc").drop_duplicates("delivery_start_utc")
    settlement = settlement.set_index("delivery_start_utc").sort_index()
    phases = closed_episodes(settlement.price)
    records = []
    for path_to in sorted(output.glob("2*/forecast.json")):
        record = json.loads(path_to.read_text())
        issue = pd.Timestamp(record[ISSUE])
        generated = pd.Timestamp(record["generated_at_utc"])
        if (record["manifest_sha256"] != sha(path.read_bytes()) or not
                pd.Timestamp(manifest["frozen_at"]) < issue <= generated <= issue+GRACE
                or record["forecasts"] != market_inputs(path_to.parent, issue)):
            raise ValueError("Amistad prospect record failed audit")
        actual = settlement.loc[issue] if issue in settlement.index else None
        if actual is not None and (
            actual.published_at_utc <= generated or actual.published_at_utc > pd.Timestamp.now(tz="UTC")
        ):
            raise ValueError("Invalid Amistad prospect settlement")
        for buffer, values_at in record["forecasts"].items():
            records.append({ISSUE: issue, "generated": generated, "buffer": int(buffer),
                            "outlook_versions": len(values_at["reports"])-1,
                            "actual": None if actual is None else actual.price, **values_at["forecasts"]})
    rows = pd.DataFrame(records, columns=[ISSUE, "generated", "buffer", "outlook_versions", "actual", *MODELS])
    rows.to_csv(output/"prospective_coverage.csv", index=False)
    metrics, counts = [], []
    for buffer in BUFFERS:
        sample = rows.loc[rows.buffer.eq(buffer)].dropna(subset=["actual"]).set_index(ISSUE).sort_index()
        complete = complete_events(phases, sample.index)
        stamps = [stamp for start, points in complete.groupby("event_start")
                  for stamp in pd.date_range(start, points.quarter.max(), freq=rt_dispatch.QUARTER)]
        details = sample.loc[stamps].copy()
        if not details.empty:
            previous = settlement.price.reindex(details.index-rt_dispatch.QUARTER).to_numpy()
            details["realized_change"] = details.actual-previous
        counts.append({"buffer": buffer, "settled_quarters": len(sample),
                       "complete_events": complete.event_start.nunique(), "whole_event_quarters": len(details)})
        groups = {"settled": sample, "whole_events": details}
        if not details.empty:
            groups["large_drops"] = details.loc[details.realized_change.le(-100)]
        metrics.extend({"buffer": buffer, "cohort": name, "model": key,
                        **score(frame.actual.to_numpy(), frame[key].to_numpy())}
                       for name, frame in groups.items() if not frame.empty for key in MODELS)
    pd.DataFrame(counts).to_csv(output/"event_coverage.csv", index=False)
    pd.DataFrame(metrics, columns=["buffer", "cohort", "model", "n", "mae", "bias", "rmse",
                                   "above_200_count", "above_200_mae", "above_200_detected",
                                   "above_200_false_alerts"]).to_csv(output/"prospective_metrics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--window", nargs=2)
    mode.add_argument("--settlements", nargs="+", type=Path)
    args = parser.parse_args()
    if args.window:
        follow(args.output, *(pd.Timestamp(value).tz_convert("UTC") for value in args.window))
    else:
        results(args.output, args.settlements)
