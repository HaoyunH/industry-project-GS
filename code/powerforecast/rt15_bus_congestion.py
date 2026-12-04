"""Test whether North Hub electrical-bus dispersion adds to 15-minute forecasts."""

import argparse
import hashlib
import json
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .rt15_dispatch_headroom import document_run
from .rt15_experiment import score
from .rt15_fundamentals import listing
from .rt15_geography import BASIS, CORE, HUBS, NORTH, PEERS, SHARED
from .rt15_sequence_research import event_phases
from .rt_dispatch import QUARTER, time_utc
from .rt_grid_signals import read_payload

MAP_COLUMNS = ["ELECTRICAL_BUS", "HUB_BUS_NAME", "HUB"]
MAP_IDS = ("1294503510", "1297268135")
BASE = list(dict.fromkeys(CORE + SHARED + BASIS))
LEVELS = ["bus_north_vs_peers", "bus_north_vs_last_hub"]
DISPERSION = ["bus_north_span", "bus_peer_span", "bus_north_mean_minus_median",
              "bus_north_fraction_above_peers_20", "bus_north_fraction_below_peers_20"]


def decode_map(path):
    raw = path.read_bytes()
    with ZipFile(BytesIO(raw)) as archive:
        member, = (name for name in archive.namelist() if "Electrical_BusMap_To_HUB_" in name)
        mapping = pd.read_csv(archive.open(member), dtype=str, usecols=MAP_COLUMNS)
    return mapping.loc[mapping.HUB.isin(HUBS)].drop_duplicates(), hashlib.sha256(raw).hexdigest()


def bus_groups(mapping, prices):
    joined = mapping.merge(prices, left_on="ELECTRICAL_BUS", right_on="ElectricalBus", how="left",
                           validate="many_to_one")
    groups = joined.groupby(["HUB", "HUB_BUS_NAME"]).CappedLMP.agg(["size", "count", "mean"])
    if (groups["count"].eq(0)).any():
        return None
    return groups


def bus_stats(groups):
    prices = groups["mean"]
    north = prices.loc[NORTH]
    peer_means = prices.groupby(level="HUB").mean().loc[PEERS]
    ref = peer_means.median()
    spans = prices.groupby(level="HUB").quantile(.9) - prices.groupby(level="HUB").quantile(.1)
    return {"bus_north_mean": north.mean(), "bus_north_vs_peers": north.mean() - ref,
            "bus_north_span": spans.loc[NORTH], "bus_peer_span": spans.loc[PEERS].median(),
            "bus_north_mean_minus_median": north.mean() - north.median(),
            "bus_north_fraction_above_peers_20": north.gt(ref + 20).mean(),
            "bus_north_fraction_below_peers_20": north.lt(ref - 20).mean(),
            "bus_north_group_count": len(north), "unpriced_electrical_buses": (groups["size"] - groups["count"]).sum()}


def input_sources(folder):
    versions = [decode_map(folder / f"map_{doc_id}.zip") for doc_id in MAP_IDS]
    first, second = (item[0] for item in versions)
    # Require the same mapped membership across the two published network versions.
    if set(first.itertuples(index=False, name=None)) != set(second.itertuples(index=False, name=None)):
        raise ValueError("The four-hub membership changed between map versions")
    listed = json.loads((folder / "map_listing.json").read_text())["ListDocsByRptTypeRes"]["DocumentList"]
    publications = {row["Document"]["DocID"]: pd.Timestamp(row["Document"]["PublishDate"]).tz_convert("UTC")
                    for row in listed}
    pd.DataFrame([{"doc_id": doc_id, "published_at_utc": publications[doc_id], "sha256": digest}
                  for doc_id, (_, digest) in zip(MAP_IDS, versions)]).to_csv(folder / "map_provenance.csv", index=False)
    return first, publications[MAP_IDS[0]], versions[0][1]


def dispatch_snapshot(path, mapping):
    blob = path.read_bytes()
    table = read_payload(blob)
    (stamp, flag), = table[["SCEDTimestamp", "RepeatedHourFlag"]].drop_duplicates().itertuples(index=False, name=None)
    table = table.loc[table.ElectricalBus.isin(mapping.ELECTRICAL_BUS)]
    if not np.isfinite(table.CappedLMP).all():
        raise ValueError(f"Invalid dispatch prices in {path.name}")
    return time_utc(stamp, flag), hashlib.sha256(blob).hexdigest(), bus_groups(mapping, table)


def inputs(base, folder, mapping, map_time, map_hash):
    if base.issue_at_utc.min() < map_time:
        raise ValueError("The first map was unavailable before the start of the replay")
    for source in ("sced_published", "rtd_published", "earlier_rtd_posted",
                   "last_settlement_published", "adders_published_at_utc"):
        if base[source].gt(base.issue_at_utc).any():
            raise ValueError(f"Post-cutoff market input in {source}")
    docs = listing(11485, folder / "bus_listing.json")
    times = pd.DatetimeIndex(docs.posted)

    @lru_cache(maxsize=16)
    def snapshot(doc_id):
        return dispatch_snapshot(folder / "raw" / f"{doc_id}.zip", mapping)

    records = []
    for row in base.itertuples(index=False):
        issue = row.issue_at_utc
        start = times.searchsorted(issue - QUARTER)
        for minutes in (0, 5):
            delay = pd.Timedelta(minutes=minutes)
            end = times.searchsorted(issue - delay, side="right")
            if start >= end:
                continue
            doc = next(docs.iloc[end-1:end].itertuples(index=False))
            run, checksum, groups = snapshot(doc.DocID)
            if run != document_run(doc) or not issue-QUARTER <= run <= doc.posted <= issue-delay:
                raise ValueError(f"Cutoff or run mismatch in electrical bus report {doc.DocID}")
            if groups is None:
                continue
            stats = bus_stats(groups)
            records.append({"issue_at_utc": issue, "delay_min": minutes, "bus_run": run,
                            "bus_posted": doc.posted, "bus_doc_id": doc.DocID, "bus_sha256": checksum,
                            "map_sha256": map_hash, "map_posted": map_time, **stats,
                            "bus_north_vs_last_hub": stats["bus_north_mean"] - row.sced_last})
    audit = pd.DataFrame(records)
    return base.merge(audit, on="issue_at_utc", validate="one_to_many")


def audit_dispatch(frame, folder, mapping, dispatch_file):
    dispatch = pd.read_parquet(dispatch_file)[["run", "published", "lmp", "doc_id", "sha256"]]
    checks = frame[["issue_at_utc", "delay_min", "bus_run", "bus_north_mean", "bus_doc_id"]].merge(
        dispatch, left_on="bus_run", right_on="run", validate="many_to_one", how="left")
    checks["difference_mwh"] = checks.bus_north_mean - checks.lmp
    checks.to_csv(folder / "same_run_hub_validation.csv", index=False)
    docs = listing(11485, folder / "bus_listing.json")
    start, stop = pd.Timestamp("2026-11-12T03:30Z"), pd.Timestamp("2026-11-12T04:45Z")
    runs = []
    for doc in docs.loc[docs.posted.between(start, stop)].itertuples(index=False):
        run, checksum, groups = dispatch_snapshot(folder / "raw" / f"{doc.DocID}.zip", mapping)
        if run != document_run(doc) or run > doc.posted:
            raise ValueError(f"Reversal audit has inconsistent run times in {doc.DocID}")
        runs.append({"run": run, "bus_posted": doc.posted, "bus_doc_id": doc.DocID,
                     "bus_sha256": checksum, **bus_stats(groups)})
    pd.DataFrame(runs).merge(dispatch, on="run", validate="one_to_one", how="left").to_csv(
        folder / "reversal_dispatch_runs.csv", index=False)


def evaluate(frame, output):
    quiet = pd.Timestamp("2026-11-12T06:00Z")
    later = quiet + pd.Timedelta(days=3)
    variants = {"market": BASE, "bus_levels": BASE + LEVELS,
                "bus_dispersion": BASE + LEVELS + DISPERSION}
    metrics, predictions = [], []
    common = frame.groupby("issue_at_utc").delay_min.nunique().loc[lambda n: n.eq(2)].index
    selected = frame.loc[frame.issue_at_utc.isin(common)]
    for minutes, panel in selected.groupby("delay_min"):
        train = panel.loc[panel.issue_at_utc.lt(quiet) & panel.actual_published_at.le(quiet)]
        test = panel.loc[panel.issue_at_utc.ge(quiet)].copy()
        forecast = {"latest_dispatch": test.sced_last, "fixed_stress": test.prior_stress_rule}
        for label, columns in variants.items():
            models = {"median_regression": make_pipeline(StandardScaler(), QuantileRegressor(alpha=.03)),
                      "lightgbm": LGBMRegressor(objective="quantile", alpha=.5, n_estimators=60,
                                                num_leaves=7, min_child_samples=8, n_jobs=1,
                                                verbosity=-1, random_state=2026)}
            for family, model in models.items():
                name = f"{family}_{label}"
                model.fit(train[columns], train.actual-train.sced_last)
                forecast[name] = test.sced_last + model.predict(test[columns])
                joblib.dump({"model": model, "features": columns, "fit_cutoff": quiet,
                             "last_train_label_publication": train.actual_published_at.max()},
                            output / f"delay_{minutes}min_{name}.joblib.gz", compress=3)
        test = test.assign(**forecast)
        for window, keep in (("quiet", test.issue_at_utc.lt(later)), ("later_no_refit", test.issue_at_utc.ge(later))):
            for name in forecast:
                metrics.append({"delay_minutes": minutes, "window": window, "model": name,
                                "n_train": 0 if name in ("latest_dispatch", "fixed_stress") else len(train),
                                **score(test.loc[keep, "actual"].to_numpy(), test.loc[keep, name].to_numpy())})
        predictions.append(test[["issue_at_utc", "delay_min", "actual", *forecast]])
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "predictions.csv", index=False)
    phase_data = []
    for minutes, panel in selected.groupby("delay_min"):
        for phase, mask in event_phases(panel).items():
            phase_data.append(panel.loc[mask, ["issue_at_utc", "delay_min", "actual", "sced_last",
                                                "SystemLambda", "north_rtd", "bus_run", "bus_north_mean",
                                                *LEVELS, *DISPERSION]].assign(phase=phase))
    pd.concat(phase_data, ignore_index=True).to_csv(output / "november_event_diagnostic.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dispatch-ledger", type=Path, required=True)
    args = parser.parse_args()
    market = pd.read_parquet(args.panel)
    mapping, map_time, map_hash = input_sources(args.output)
    frame = inputs(market, args.output, mapping, map_time, map_hash)
    frame.to_parquet(args.output / "admitted_bus_features.parquet", index=False)
    evaluate(frame, args.output)
    audit_dispatch(frame, args.output, mapping, args.dispatch_ledger)
