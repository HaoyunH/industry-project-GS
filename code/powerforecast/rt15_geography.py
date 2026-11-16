"""Forecast the shared and North-specific parts of a 15-minute ERCOT price."""
import argparse
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .rt15_data import normalize
from .rt15_experiment import score
from .rt15_sequence_research import event_phases
from .rt_dispatch import FIVE, QUARTER, time_utc
from .rt_grid_signals import read_payload

HUBS = ["HB_NORTH", "HB_SOUTH", "HB_HOUSTON", "HB_WEST"]
NORTH, *PEERS = HUBS
CORE = ["north_rtd_gap", "north_rtd_ramp", "north_sced_move", "settlement_gap", "lambda_gap"]
SHARED = ["peer_rtd_gap", "peer_rtd_ramp", "peer_sced_move", "peer_lambda_gap",
          "peer_rtd_revision", "revision_available"]
BASIS = ["basis_rtd_gap", "basis_rtd_ramp", "basis_sced_move", "basis_sced",
         "basis_rtd_revision", "revision_available", "peer_spread"]


def read_checked(path, sha):
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != sha:
        raise ValueError(f"Original report checksum mismatch for {path.name}")
    return read_payload(blob)


def components(prices):
    peer = prices[PEERS].median(axis=1)
    return pd.DataFrame({"peer": peer, "basis": prices[NORTH] - peer, "north": prices[NORTH]})


def dispatch_ledger(cache):
    north = pd.read_parquet(cache / "sced_north.parquet").drop_duplicates("run").sort_values("published")
    views = []
    for row in north.itertuples(index=False):
        raw = read_checked(cache / "sced" / f"{row.doc_id}.zip", row.sha256)
        region = raw.loc[raw.SettlementPoint.isin(HUBS)]
        prices = region.set_index("SettlementPoint").LMP.reindex(HUBS)
        if len(region) != len(HUBS) or prices.isna().any() or not np.isclose(row.lmp, prices[NORTH]):
            raise ValueError(f"Wrong hub dispatch rows in {row.doc_id}")
        recorded = region[["SCEDTimestamp", "RepeatedHourFlag"]].drop_duplicates()
        t, flag = recorded.iloc[0]
        if len(recorded) != 1 or time_utc(t, flag) != row.run or row.run > row.published:
            raise ValueError("Dispatch run timestamp mismatch")
        views.append({"posted": row.published, "doc_id": row.doc_id, "sha256": row.sha256, **prices.to_dict()})
    return pd.DataFrame(views).set_index("posted")


def lookahead_ledger(cache, revisions):
    root = revisions or cache
    north = pd.read_parquet(root / "rtd_north.parquet").sort_values("published")
    snapshots = {}
    meta = {}
    for doc_id, known in north.groupby("doc_id", sort=False):
        path = root / "rtd" / f"{doc_id}.zip"
        if not path.exists():
            path = cache / "rtd" / path.name
        posted, = known.published.unique()
        run, = known.run.unique()
        sha, = known.sha256.unique()
        if run > posted or posted in snapshots:
            raise ValueError("Noncausal or duplicated look-ahead report")
        raw = read_checked(path, sha)
        region = raw.loc[raw.SettlementPoint.isin(HUBS)].copy()
        keys = region[["IntervalEnding", "IntervalRepeatedHourFlag"]].drop_duplicates().copy()
        keys["end"] = [time_utc(t, flag) for t, flag in keys.itertuples(index=False, name=None)]
        region = region.merge(keys, on=["IntervalEnding", "IntervalRepeatedHourFlag"], validate="many_to_one")
        prices = region.pivot(index="end", columns="SettlementPoint", values="LMP").reindex(columns=HUBS)
        original = known.set_index("ending").lmp.sort_index()
        if prices.isna().any().any() or not np.allclose(prices[NORTH].reindex(original.index), original):
            raise ValueError(f"Wrong hub look-ahead rows in {doc_id}")
        snapshots[posted] = components(prices)
        meta[posted] = (doc_id, sha)
    return snapshots, meta


def settlement_ledger(cache):
    original = pd.read_csv(cache / "original_publications.csv", dtype={"document_id": str},
                           parse_dates=["delivery_start_utc", "published_at_utc"])
    original = original.sort_values("published_at_utc").drop_duplicates("delivery_start_utc")
    records = []
    for row in original.itertuples(index=False):
        raw = read_checked(cache / "raw" / f"{row.document_id}.zip", row.sha256)
        region = raw.loc[raw.SettlementPointName.isin(HUBS)]
        prices = region.set_index("SettlementPointName").SettlementPointPrice.reindex(HUBS)
        key = ["DeliveryDate", "DeliveryHour", "DeliveryInterval", "DSTFlag"]
        if region[key].drop_duplicates().shape[0] != 1:
            raise ValueError("Settlement hubs use different delivery periods")
        check = region.loc[region.SettlementPointName.eq(NORTH)]
        sample = normalize(check[["DeliveryDate", "DeliveryHour", "DeliveryInterval", "DSTFlag",
                                  "SettlementPointPrice"]].itertuples(index=False, name=None)).iloc[0]
        if (len(region) != len(HUBS) or prices.isna().any() or not np.isclose(row.price, prices[NORTH])
                or sample.delivery_start_utc != row.delivery_start_utc
                or row.published_at_utc < row.delivery_start_utc + QUARTER):
            raise ValueError("Four-hub settlement mismatch")
        records.append({"issue_at_utc": row.delivery_start_utc, "settlement_posted": row.published_at_utc,
                        "settlement_doc_id": row.document_id, "settlement_sha256": row.sha256,
                        **prices.to_dict()})
    result = pd.DataFrame(records).set_index("issue_at_utc").sort_index()
    dispatch = components(result).add_suffix("_settled")
    return result.join(dispatch).reset_index()


def align(market, sced, rtd, metadata):
    rows = []
    vintage_times = pd.DatetimeIndex(sorted(rtd))
    sced_components = components(sced)
    for row in market.itertuples(index=False):
        issue = row.issue_at_utc
        if not issue - QUARTER <= row.sced_published <= issue or not issue - QUARTER <= row.rtd_published <= issue:
            raise ValueError("Source not available by issue")
        paths = sced.loc[:row.sced_published].tail(3)
        recent = sced_components.loc[paths.index]
        ends = [issue + step*FIVE for step in (1, 2, 3)]
        upcoming = rtd[row.rtd_published].reindex(ends)
        if len(paths) != 3 or upcoming.isna().any().any():
            raise ValueError("Original snapshots do not cover all expected periods")
        latest = recent.iloc[-1]
        mean = upcoming.mean()
        if not np.allclose([latest.north, mean.north], [row.sced_last, row.rtd_mean]):
            raise ValueError("Four-hub reconstruction disagrees with original North Hub forecast")
        older = vintage_times[vintage_times.searchsorted(issue-QUARTER):
                              vintage_times.searchsorted(row.rtd_published, side="left")]
        earlier_stamp = next((t for t in reversed(older) if not rtd[t].reindex(ends).isna().any().any()), None)
        previous = rtd[earlier_stamp].reindex(ends).mean() if earlier_stamp is not None else mean
        latest_sced = paths.iloc[-1]
        view = {"issue_at_utc": issue, "peer_spread": latest_sced[PEERS].max() - latest_sced[PEERS].min(),
                "revision_available": int(earlier_stamp is not None), "earlier_rtd_posted": earlier_stamp,
                "sced_doc_id": latest_sced.doc_id, "sced_sha256": latest_sced.sha256,
                "rtd_doc_id": metadata[row.rtd_published][0], "rtd_sha256": metadata[row.rtd_published][1],
                "earlier_rtd_doc_id": metadata[earlier_stamp][0] if earlier_stamp is not None else None,
                "earlier_rtd_sha256": metadata[earlier_stamp][1] if earlier_stamp is not None else None}
        for hub in HUBS:
            view[f"{hub}_sced"] = latest_sced[hub]
        for name in recent:
            view.update({f"{name}_sced": latest[name], f"{name}_sced_move": latest[name]-recent[name].mean(),
                         f"{name}_rtd": mean[name], f"{name}_rtd_gap": mean[name]-latest[name],
                         f"{name}_rtd_ramp": upcoming[name].iloc[-1]-upcoming[name].iloc[0],
                         f"{name}_rtd_revision": mean[name]-previous[name]})
        rows.append(view)
    return pd.DataFrame(rows)


def regional_reversal(rows):
    """An event-inspired challenger that discounts a positive North premium."""
    falling = rows.revision_available.eq(1) & rows.SystemLambda.ge(200)
    falling &= rows.peer_rtd_revision.lt(0) & rows.basis_rtd_revision.lt(0) & rows.basis_sced.gt(0)
    reduced_premium = (rows.basis_sced + rows.basis_rtd_revision).clip(lower=0)
    return (rows.peer_rtd + reduced_premium).where(falling, rows.prior_stress_rule)


def north_reversal(rows):
    fallback = rows.revision_available.eq(1) & rows.SystemLambda.ge(200)
    fallback &= rows.north_rtd.lt(rows.north_sced) & rows.north_rtd_revision.lt(0)
    return rows.prior_stress_rule + .5 * rows.north_rtd_revision.where(fallback, 0.)



def evaluate(frame, folder):
    event = pd.Timestamp("2026-11-11T06:00Z")
    quiet = event + pd.Timedelta(days=1)
    later = quiet + pd.Timedelta(days=3)
    metrics, predictions = [], []
    fitted = {}
    all_features = list(dict.fromkeys(CORE + SHARED + BASIS))
    model_dir = folder / "models"
    model_dir.mkdir(exist_ok=True)
    for split, cutoff, start, end in [
        ("spike_day", event, event, quiet), ("quiet", quiet, quiet, later),
        ("later_no_refit", quiet, later, frame.issue_at_utc.max()+QUARTER),
    ]:
        train = frame.loc[frame.issue_at_utc.lt(cutoff) & frame.settlement_posted.le(cutoff)]
        test = frame.loc[frame.issue_at_utc.ge(start) & frame.issue_at_utc.lt(end)].copy()
        estimates = {"latest_dispatch": test.north_sced, "ercot_lookahead": test.north_rtd,
                     "stress_rule": test.prior_stress_rule,
                     "north_only_reversal_rule": north_reversal(test),
                     "regional_reversal_rule": regional_reversal(test),
                     "peer_lookahead_and_north_dispatch_spread": test.peer_rtd+test.basis_sced,
                     "peer_dispatch_and_north_lookahead_spread": test.peer_sced+test.basis_rtd}
        def component(family, name, target, columns):
            if split == "later_no_refit":
                model = fitted[name]
            else:
                model = (make_pipeline(StandardScaler(), QuantileRegressor(alpha=.03))
                         if family == "linear" else LGBMRegressor(
                             objective="quantile", alpha=.5, n_estimators=60, num_leaves=7,
                             min_child_samples=8, verbosity=-1, n_jobs=1, random_state=2026))
                model.fit(train[columns], train[f"{target}_settled"]-train[f"{target}_sced"])
            if split == "quiet":
                fitted[name] = model
                joblib.dump({"estimator": model, "columns": columns, "anchor": f"{target}_sced",
                             "training_max_publication": str(train.settlement_posted.max())},
                            model_dir / f"{name}.joblib.gz", compress=3)
            return test[f"{target}_sced"] + model.predict(test[columns])

        for family in ("linear", "lightgbm"):
            estimates[f"{family}_north_only"] = component(family, f"{family}_north", "north", CORE)
            estimates[f"{family}_geography_direct"] = component(family, f"{family}_direct", "north", all_features)
            test[f"{family}_peer_estimate"] = component(family, f"{family}_peer", "peer", SHARED)
            test[f"{family}_basis_estimate"] = component(family, f"{family}_basis", "basis", BASIS)
            estimates[f"{family}_geography_split"] = test[f"{family}_peer_estimate"] + test[f"{family}_basis_estimate"]
        test = test.assign(split=split, **estimates)
        windows = {"all_quarters": pd.Series(True, index=test.index)}
        if split == "spike_day":
            windows.update(event_phases(test))
        for phase, mask in windows.items():
            sub = test.loc[mask]
            for name in estimates:
                metrics.append({"split": split, "phase": phase, "model": name, "n_train": len(train),
                                **score(sub.actual.to_numpy(), sub[name].to_numpy())})
        predictions.append(test)
    pd.DataFrame(metrics).to_csv(folder / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(folder / "predictions.csv", index=False)


def assemble_panel(market, cache, revision_cache=None):
    wanted = ["issue_at_utc", "actual", "actual_published_at", "sced_published", "rtd_published",
              "last_settlement_published", "adders_published_at_utc",
              "sced_last", "rtd_mean", "last_settlement", "SystemLambda", "prior_stress_rule"]
    market = market[wanted].copy().sort_values("issue_at_utc")
    market.issue_at_utc = pd.to_datetime(market.issue_at_utc, utc=True).astype("datetime64[ns, UTC]")
    for name in ["sced_published", "rtd_published", "actual_published_at",
                 "last_settlement_published", "adders_published_at_utc"]:
        market[name] = pd.to_datetime(market[name], utc=True).astype("datetime64[ns, UTC]")
        if name != "actual_published_at" and not market[name].le(market.issue_at_utc).all():
            raise ValueError(f"Missing or late {name}")
    sced = dispatch_ledger(cache)
    rtd, metadata = lookahead_ledger(cache, revision_cache)
    features = align(market, sced, rtd, metadata)
    labels = settlement_ledger(cache)
    merged = market.merge(features, on="issue_at_utc", validate="one_to_one").merge(
        labels, on="issue_at_utc", validate="one_to_one")
    if (len(merged) != len(market) or not np.allclose(merged.actual, merged.north_settled)
            or not merged.actual_published_at.eq(merged.settlement_posted).all()):
        raise ValueError("Matched settlement coverage or timing differs")
    merged["settlement_gap"] = merged.last_settlement - merged.north_sced
    merged["lambda_gap"] = merged.SystemLambda - merged.north_sced
    merged["peer_lambda_gap"] = merged.SystemLambda - merged.peer_sced
    return merged


def run(folder, original, original_rtd, original_market, forward):
    first = pd.read_parquet(original_market).rename(columns={"stress_guided_rtd_with_ramp": "prior_stress_rule"})
    second = pd.read_csv(forward / "predictions.csv")
    frames = [assemble_panel(first, original, original_rtd), assemble_panel(second, forward)]
    panel = pd.concat(frames, ignore_index=True)
    if panel.issue_at_utc.duplicated().any():
        raise ValueError("The matched test windows overlap")
    panel.to_parquet(folder / "admitted_four_hub_panel.parquet", index=False)
    evaluate(panel, folder)


def frozen_replay(folder, forward, models):
    frame = assemble_panel(pd.read_csv(forward / "predictions.csv"), forward)
    estimates = {"latest_dispatch": frame.north_sced, "stress_rule": frame.prior_stress_rule,
                 "north_only_reversal_rule": north_reversal(frame),
                 "regional_reversal_rule": regional_reversal(frame)}
    for family in ("linear", "lightgbm"):
        for part in ("north", "direct", "peer", "basis"):
            name = f"{family}_{part}"
            bundle = joblib.load(models / f"{name}.joblib.gz")
            if pd.Timestamp(bundle["training_max_publication"]) >= frame.issue_at_utc.min():
                raise ValueError(f"Training labels for {name} overlap the held-out quarter")
            estimates[name] = (frame[bundle["anchor"]]
                               + bundle["estimator"].predict(frame[bundle["columns"]]))
        estimates[f"{family}_split"] = estimates[f"{family}_peer"] + estimates[f"{family}_basis"]
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(folder / "admitted_four_hub_panel.parquet", index=False)
    frame.assign(**estimates).to_csv(folder / "predictions.csv", index=False)
    metrics = [{"model": name, **score(frame.actual.to_numpy(), prices.to_numpy())}
               for name, prices in estimates.items() if not name.endswith(("_peer", "_basis"))]
    pd.DataFrame(metrics).to_csv(folder / "metrics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "forward"):
        parser.add_argument("--" + arg, type=Path, required=True)
    for arg in ("original", "original-rtd", "original-market", "frozen-models"):
        parser.add_argument("--" + arg, type=Path)
    arguments = parser.parse_args()
    if arguments.frozen_models:
        frozen_replay(arguments.folder, arguments.forward, arguments.frozen_models)
    else:
        if not all((arguments.original, arguments.original_rtd, arguments.original_market)):
            parser.error("The training comparison requires all three original-replay paths")
        run(arguments.folder, arguments.original, arguments.original_rtd,
            arguments.original_market, arguments.forward)
