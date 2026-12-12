"""Freeze prospective Amistad models using a reconstructed preceding settlement."""

import argparse
import json
from pathlib import Path
import tempfile
import time

import pandas as pd
import requests

from . import rt15_amistad as market
from . import rt15_amistad_geography as geography
from . import rt15_amistad_intraquarter as intraquarter
from . import rt15_amistad_live as control
from . import rt15_intraquarter_audit as audit
from . import rt15_prior_quarter as prior
from . import rt15_sced_adder_capture as adders
from . import rt_dispatch
from .http import session
from .paper_rt15_node_identity import scan
from .paper_rt15_reserve_tail import complete_events
from .rt15_battery_shadow import sleep_until
from .rt15_curve_results import closed_episodes
from .rt15_experiment import score
from .rt15_fundamentals import LIST
from .rt15_geography_shadow import GRACE, sha

ISSUE = "issue_at_utc"
MODELS = (*control.MODELS, "previous_proxy", "half_proxy_half_dispatch", "confirmed_switch", "confirmed_addition")
QUARTER = rt_dispatch.QUARTER


def frozen_hashes():
    extra = (__file__, intraquarter.__file__, audit.__file__, prior.__file__, adders.__file__)
    return control.rule_hashes() | {Path(path).name: sha(Path(path).read_bytes()) for path in extra}


def capture(root, issue):
    rt_dispatch.fetch_reports(root, "sced", start=issue-QUARTER, end=issue+QUARTER)
    with session() as client:
        response = client.get(LIST, params={"reportTypeId": 13221}, timeout=12)
        response.raise_for_status()
    (root/"adders.json").write_bytes(response.content)
    adders.collect(pd.read_parquet(root/"sced_north.parquet"), [root], root)


def confirmed(reports):
    if not {"latest", "previous"}.issubset(reports):
        return False
    quote = {name: report["means"] for name, report in reports.items()}
    shared = [quote[name][geography.WEST]-quote["dispatch"][geography.WEST]
              for name in ("latest", "previous")]
    local = [quote[name][market.NODE]-quote["dispatch"][market.NODE]
             for name in ("latest", "previous")]
    basis = [target-reference for target, reference in zip(local, shared)]
    return any(a*b > 0 and min(abs(a), abs(b)) >= 50 for a, b in (shared, basis))


def forecasts(root, parent, issue):
    recorded = json.loads((parent/"forecast.json").read_text())
    market_time = pd.Timestamp(recorded["generated_at_utc"])
    if (pd.Timestamp(recorded[ISSUE]) != issue or not issue <= market_time <= issue+GRACE
            or recorded["forecasts"] != control.market_inputs(parent, issue)):
        raise ValueError("The earlier live market record failed audit")
    dispatch = market.read_clocked([root], "sced").rename(columns={market.NODE: "lmp"})
    dispatch = dispatch.drop_duplicates("run").dropna(subset=["lmp"]).sort_values("run")
    ledger = pd.read_csv(root/"sced_adder_ledger.csv", parse_dates=["run", "adder_posted"], dtype={"adder_doc": str})
    for doc, digest in ledger[["adder_doc", "adder_sha256"]].itertuples(index=False):
        if sha((root/"raw"/f"{doc}.zip").read_bytes()) != digest:
            raise ValueError("Original adder checksum mismatch")
    adjusted = prior.combine_sced_adders(dispatch, ledger)
    models = {}
    for buffer, values in recorded["forecasts"].items():
        cutoff = issue-pd.Timedelta(minutes=int(buffer))
        start = issue-QUARTER
        observation = audit.observed_area(start, cutoff, adjusted)
        if observation is None:
            continue
        proxy = intraquarter.carry(observation, (cutoff-start).total_seconds())
        existing = values["forecasts"]
        dispatch_price, west = (existing[key] for key in ("local_dispatch", "west_hub_split_moves"))
        delta = west-dispatch_price
        models[buffer] = {"predictions": existing | {"previous_proxy": proxy,
                          "half_proxy_half_dispatch": .5*(proxy+dispatch_price),
                          "confirmed_switch": west if confirmed(values["reports"]) else proxy,
                          "confirmed_addition": proxy+delta},
                          "last_input_posted": str(observation["last_dispatch_publication"]),
                          "input_documents": observation["dispatch_docs"],
                          "input_hashes": observation["dispatch_hashes"]}
    return models


def follow(root, parent, first, last):
    root.mkdir(parents=True, exist_ok=True)
    path = root/"manifest.json"
    manifest = {"frozen_at": pd.Timestamp.now(tz="UTC").isoformat(), "sha256": frozen_hashes(),
                "models": list(MODELS), "publication_buffers_minutes": list(control.BUFFERS)}
    if path.exists():
        manifest = json.loads(path.read_text())
    else:
        with path.open("x") as stream:
            json.dump(manifest, stream, indent=2)
    if (manifest["sha256"] != frozen_hashes() or not pd.Timestamp(manifest["frozen_at"]) < first <= last
            or first != first.floor("15min") or last != last.floor("15min")):
        raise ValueError("Freeze the rules before the first forecast and use quarter boundaries")
    print(f"Scheduled Amistad proxy experiment from {first} through {last}", flush=True)
    for issue in pd.date_range(first, last, freq=QUARTER):
        sleep_until(issue)
        key = issue.strftime("%Y%m%dT%H%MZ")
        folder = root/key
        market_folder = parent/key
        if folder.exists():
            continue
        try:
            if pd.Timestamp.now(tz="UTC") > issue+GRACE:
                raise ValueError("Missed the live deadline")
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                staged = Path(tmp)/"record"
                staged.mkdir()
                capture(staged, issue)
                while not (market_folder/"forecast.json").is_file() and pd.Timestamp.now(tz="UTC") < issue+GRACE:
                    time.sleep(.5)
                estimates = forecasts(staged, market_folder, issue)
                now = pd.Timestamp.now(tz="UTC")
                if now > issue+GRACE or not estimates:
                    raise ValueError("No eligible proxy forecast before deadline")
                record = {ISSUE: str(issue), "generated_at_utc": str(now), "forecasts": estimates,
                          "manifest_sha256": sha(path.read_bytes()),
                          "parent_sha256": sha((market_folder/"forecast.json").read_bytes())}
                (staged/"forecast.json").write_text(json.dumps(record, allow_nan=False, indent=2))
                staged.rename(folder)
                print(f"{issue} proxy forecasts saved for buffers {list(estimates)}", flush=True)
        except (OSError, ValueError, requests.RequestException) as error:
            print(f"{issue} skipped: {error}", flush=True)


def results(root, parent, settlements):
    path = root/"manifest.json"
    manifest = json.loads(path.read_text())
    if manifest["sha256"] != frozen_hashes():
        raise ValueError("Frozen proxy code changed")
    data = pd.concat([scan(source)[0] for source in settlements], ignore_index=True)
    data = data.loc[data.point.eq(market.NODE)].sort_values("published_at_utc")
    data = data.drop_duplicates("delivery_start_utc").set_index("delivery_start_utc").sort_index()
    phases = closed_episodes(data.price)
    rows = []
    for record_path in sorted(root.glob("2*/forecast.json")):
        record = json.loads(record_path.read_text())
        issue = pd.Timestamp(record[ISSUE])
        generated = pd.Timestamp(record["generated_at_utc"])
        market_folder = parent/record_path.parent.name
        if (record["manifest_sha256"] != sha(path.read_bytes())
                or record["parent_sha256"] != sha((market_folder/"forecast.json").read_bytes())
                or not pd.Timestamp(manifest["frozen_at"]) < issue <= generated <= issue+GRACE
                or record["forecasts"] != forecasts(record_path.parent, market_folder, issue)):
            raise ValueError("Invalid frozen proxy forecast")
        quote = data.loc[issue] if issue in data.index else None
        if quote is not None and (quote.published_at_utc <= generated or quote.published_at_utc > pd.Timestamp.now(tz="UTC")):
            raise ValueError("Settlement was unavailable for prospective scoring")
        rows.extend({ISSUE: issue, "generated_at_utc": generated, "buffer": int(buffer),
                     "actual": None if quote is None else quote.price, **values["predictions"]}
                    for buffer, values in record["forecasts"].items())
    panel = pd.DataFrame(rows, columns=[ISSUE, "generated_at_utc", "buffer", "actual", *MODELS])
    panel.to_csv(root/"prospective_coverage.csv", index=False)
    coverage, metrics = [], []
    for buffer in control.BUFFERS:
        records = panel.loc[panel.buffer.eq(buffer)]
        sample = records.dropna(subset=["actual"]).set_index(ISSUE).sort_index()
        complete = complete_events(phases, sample.index)
        stamps = [stamp for event, points in complete.groupby("event_start")
                  for stamp in pd.date_range(event, points.quarter.max(), freq=QUARTER)]
        coverage.append({"buffer": buffer, "forecasts": len(records), "settled": len(sample),
                         "whole_events": complete.event_start.nunique(), "whole_event_quarters": len(stamps)})
        for phase, frame in (("all", sample), ("whole_events", sample.loc[stamps])):
            if not frame.empty:
                metrics.extend({"buffer": buffer, "cohort": phase, "model": key,
                                **score(frame.actual.to_numpy(), frame[key].to_numpy())} for key in MODELS)
    pd.DataFrame(coverage).to_csv(root/"event_coverage.csv", index=False)
    pd.DataFrame(metrics, columns=["buffer", "cohort", "model", "n", "mae", "bias", "rmse", "above_200_count",
                                  "above_200_mae", "above_200_detected", "above_200_false_alerts"]).to_csv(
        root/"prospective_metrics.csv", index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "parent"):
        parser.add_argument("--"+flag, required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--window", nargs=2)
    mode.add_argument("--settlements", nargs="+", type=Path)
    args = parser.parse_args()
    if args.window:
        follow(args.root, args.parent, *(pd.Timestamp(item).tz_convert("UTC") for item in args.window))
    else:
        results(args.root, args.parent, args.settlements)
