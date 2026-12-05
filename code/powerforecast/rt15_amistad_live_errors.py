"""Locate prospective Amistad misses and verify the first settlement clocks."""

import argparse
from pathlib import Path
import tempfile

import pandas as pd
import requests

from .paper_rt15_node_identity import scan
from .rt15_amistad import NODE
from .rt15_amistad_proxy_live import ISSUE, MODELS, results
from .rt15_battery_shadow import sleep_until
from .rt15_data import collect
from .rt_dispatch import QUARTER


def misses(panel, labels):
    if panel.duplicated([ISSUE, "buffer"]).any():
        raise ValueError("Duplicate prospective forecast")
    keys = [ISSUE, "published_at_utc", "document_id", "price"]
    current = labels.rename(columns={"delivery_start_utc": ISSUE})
    prior = current[keys].copy()
    prior[ISSUE] = prior[ISSUE] + QUARTER
    prior = prior.rename(columns={"published_at_utc": "prior_posted",
                                  "document_id": "prior_doc", "price": "prior_price"})
    latest = current[keys].rename(columns={"published_at_utc": "actual_posted",
                                           "document_id": "actual_doc", "price": "verified_price"})
    data = panel.merge(latest, on=ISSUE, how="left", validate="many_to_one")
    data = data.merge(prior, on=ISSUE, how="left", validate="many_to_one")
    if (not data.actual.fillna(float("inf")).eq(data.verified_price.fillna(float("inf"))).all()
            or (data.actual.notna() & data.actual_posted.le(data.generated_at_utc)).any()):
        raise ValueError("Prospective score does not match first release")
    data["settlement_change"] = data.actual - data.prior_price
    data["prior_proxy_error"] = data.previous_proxy - data.prior_price
    scored = data.loc[data.actual.notna()].copy()
    scored = scored.melt(id_vars=[ISSUE, "buffer", "generated_at_utc", "actual", "actual_posted",
                                 "actual_doc", "prior_price", "prior_posted", "prior_doc",
                                 "settlement_change", "prior_proxy_error"],
                         value_vars=MODELS, var_name="model", value_name="prediction")
    scored["error"] = scored.prediction - scored.actual
    scored["absolute_error"] = scored.error.abs()
    for comparator in ("local_dispatch", "previous_proxy"):
        baseline = scored.loc[scored.model.eq(comparator), [ISSUE, "buffer", "absolute_error"]]
        baseline = baseline.rename(columns={"absolute_error": comparator + "_abs_error"})
        scored = scored.merge(baseline, on=[ISSUE, "buffer"], validate="many_to_one")
        scored[comparator + "_mae_delta"] = scored.absolute_error - scored[comparator + "_abs_error"]
    return data, scored.sort_values(["buffer", ISSUE, "absolute_error"])


def run(root, parent, settlements, output):
    results(root, parent, settlements)
    panel = pd.read_csv(root / "prospective_coverage.csv",
                        parse_dates=[ISSUE, "generated_at_utc"])
    labels = pd.concat([scan(source)[0] for source in settlements], ignore_index=True)
    labels = labels.loc[labels.point.eq(NODE)].sort_values("published_at_utc")
    first = labels.drop_duplicates("delivery_start_utc")
    data, scored = misses(panel, first)
    output.mkdir(parents=True, exist_ok=True)
    data.to_csv(output / "quarter_release_audit.csv", index=False)
    scored.to_csv(output / "matched_errors.csv", index=False)


def collect_settlement(issue, destination):
    delivery_end = issue + QUARTER
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary) / "settlement"
        collect(delivery_end, delivery_end, staged, as_of=pd.Timestamp.now(tz="UTC"))
        first = scan(staged)[0]
        if first.loc[first.point.eq(NODE), "delivery_start_utc"].eq(issue).sum() != 1:
            raise ValueError(f"Missing original Amistad settlement for {issue}")
        staged.rename(destination)


def follow(root, parent, settlements, output, first, last):
    if not first <= last or any(stamp.floor("15min") != stamp for stamp in (first, last)):
        raise ValueError("Use an ordered window of UTC quarter boundaries")
    folder = output / "original_live_settlements"
    folder.mkdir(parents=True, exist_ok=True)
    for issue in pd.date_range(first, last, freq=QUARTER):
        destination = folder / issue.strftime("%Y%m%dT%H%MZ")
        if not destination.is_dir():
            for minutes in (18, 19, 20, 22):
                sleep_until(issue + pd.Timedelta(minutes=minutes))
                try:
                    collect_settlement(issue, destination)
                    print(f"Original Amistad settlement saved for {issue}", flush=True)
                    break
                except (OSError, ValueError, requests.RequestException) as error:
                    print(f"{issue} settlement capture at +{minutes}m: {error}", flush=True)
        if destination.is_dir():
            run(root, parent, [*settlements, *sorted(folder.iterdir())], output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "parent", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--settlements", required=True, nargs="+", type=Path)
    parser.add_argument("--follow", nargs=2, metavar=("FIRST_ISSUE", "LAST_ISSUE"))
    args = parser.parse_args()
    if args.follow:
        follow(args.root, args.parent, args.settlements, args.output,
               *(pd.Timestamp(stamp).tz_convert("UTC") for stamp in args.follow))
    else:
        run(args.root, args.parent, args.settlements, args.output)
