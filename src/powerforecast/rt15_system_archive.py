"""Compare historical ERCOT system-price and capacity signals across full event windows."""
import argparse
import hashlib
from io import BytesIO
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from openpyxl import load_workbook

from .paper_rt15 import price_design
from .paper_rt15_exogenous import day_ahead
from .paper_rt15_historical_hubs import make_panel, event_cohorts
from .rt15_experiment import score
from .rt15_sequence_research import event_phases
from .rt_dispatch import QUARTER, TZ
from .rt_grid_signals import read_payload

PRICE = ["system_lambda", "system_lambda_change", "system_gap"]
PHYSICAL = ["energy_adder", "adder_change", "supply_limit_mw", "supply_limit_change_mw",
            "down_limit_mw", "demand_response_mw", "emergency_response_mw"]
MODERN = {"RTRDPA": "energy_adder", "RTOLHSL": "supply_limit_mw", "RTOLLSL": "down_limit_mw",
          "RTDNCLR": "demand_response_mw", "RTDERS": "emergency_response_mw"}


def archive(path, *, extra_fields=None):
    with ZipFile(path) as source:
        member, = [name for name in source.namelist() if name.endswith(".xlsx")]
        book = load_workbook(BytesIO(source.read(member)), read_only=True, data_only=True)
        frames = []
        try:
            for sheet in book.worksheets:
                if sheet.title == "Report Info":
                    continue
                sheet.reset_dimensions()
                rows = sheet.values
                columns = []
                for header in islice(rows, 20):
                    columns = [str(name).strip() for name in header]
                    if "SCED Timestamp" in columns:
                        break
                if "SCED Timestamp" not in columns:
                    continue
                keep = {"SCED Timestamp": "stamped", "Repeated Hour Flag": "repeat",
                        "System Lamda": "system_lambda", **MODERN, **(extra_fields or {})}
                indices = {dst: columns.index(src) for src, dst in keep.items() if src in columns}
                records = [tuple(row[i] for i in indices.values()) for row in rows
                           if len(row) and len(row) > indices["stamped"] and row[indices["stamped"]] is not None]
                if records:
                    frames.append(pd.DataFrame.from_records(records, columns=list(indices)))
        finally:
            book.close()
    frame = pd.concat(frames, ignore_index=True)
    if not frame["repeat"].isin(["Y", "N"]).all():
        raise ValueError(f"Unrecognized DST flags in {path}")
    local = pd.to_datetime(frame.pop("stamped"))
    # Normalize the workbook's millisecond precision after localization.
    # This retains the provided repeated-hour flag on fall-back days.
    frame["run"] = (local.dt.tz_localize(TZ, ambiguous=frame.pop("repeat").eq("N").to_numpy())
                    .dt.tz_convert("UTC").dt.round("s").astype("datetime64[ns, UTC]"))
    if frame.run.duplicated().any() or not np.isfinite(frame.system_lambda).all():
        raise ValueError(f"Inconsistent SCED archive rows in {path}")
    return frame.sort_values("run").reset_index(drop=True)


def latest(index, data, lag_min):
    cutoff = pd.DatetimeIndex(index) - pd.Timedelta(minutes=lag_min)
    locs = pd.DatetimeIndex(data.run).searchsorted(cutoff, side="right") - 1
    matched = data.iloc[np.maximum(locs, 0)].set_axis(index)
    fresh = (locs >= 0) & (cutoff - matched.run <= pd.Timedelta(minutes=10))
    return matched.where(fresh)


def check_overlap(vintage, original, output):
    # Original report extracts retain whole-second market times.
    available = pd.read_parquet(original)
    available = available[["sced_time_utc", "published_at_utc", "SystemLambda", "RTRDPA"]]
    x = available.rename(columns={"sced_time_utc": "run_original"}).sort_values("run_original")
    timing = pd.merge_asof(x, vintage.sort_values("run"), left_on="run_original", right_on="run",
                           direction="nearest", tolerance=pd.Timedelta(seconds=1))
    timing["system_price_exact"] = np.isclose(timing.SystemLambda, timing.system_lambda, atol=.00005, rtol=0)
    timing["adder_exact"] = np.isclose(timing.RTRDPA, timing.energy_adder, atol=.00005, rtol=0)
    timing["original_delay_seconds"] = (timing.published_at_utc-timing.run_original).dt.total_seconds()
    timing.to_csv(output / "original_overlap.csv", index=False)


def experiment(base, physical, lag, models, output):
    x = base.copy()
    now = latest(x.index, physical, lag)
    prev = latest(x.index-QUARTER, physical, lag).set_axis(x.index)
    anchor = latest(x.index-2*QUARTER, physical, lag).set_axis(x.index)
    x["system_bump"] = now.system_lambda - anchor.system_lambda
    x["system_lambda_change"] = now.system_lambda - prev.system_lambda
    x["system_gap"] = now.system_lambda - x.lag_2
    x["adder_change"] = now.energy_adder - prev.energy_adder
    x["supply_limit_change_mw"] = now.supply_limit_mw - prev.supply_limit_mw
    x = x.join(now.drop(columns="run")).assign(archive_sced_run=now.run)
    x = x.dropna(subset=PRICE+PHYSICAL+["system_bump"])
    cutoff = pd.Timestamp("2026-07-01", tz=TZ).tz_convert("UTC")
    train = x.loc[x.index+2*QUARTER <= cutoff]
    test = x.loc[x.index >= cutoff].copy()
    preds = {"older_settlement": test.lag_2, "instant_system_change": test.lag_2+test.system_bump}
    for group, features in (("price_tree", models), ("plus_system", models+PRICE),
                            ("plus_system_and_physical", models+PRICE+PHYSICAL)):
        model = LGBMRegressor(objective="quantile", alpha=.5, n_estimators=110, num_leaves=15,
                              min_child_samples=48, n_jobs=1, verbosity=-1, random_state=17)
        model.fit(train[features], train.actual - train.lag_2)
        preds[group] = test.lag_2 + model.predict(test[features])
        joblib.dump({"estimator": model, "features": features, "assumed_release_delay_minutes": lag,
                     "last_training_delivery": str(train.index.max())}, output / f"lag{lag}_{group}.joblib.gz",
                    compress=3)
    forecasts = test[["actual", "archive_sced_run"]].assign(**preds)
    episodes = event_cohorts(base.actual)
    episodes = episodes.loc[episodes.event_start.ge(cutoff)].merge(
        forecasts.reset_index(names="quarter"), on="quarter", validate="many_to_one")
    windows = {"all": forecasts, "above_200": forecasts.loc[forecasts.actual.gt(200)]}
    windows.update({name: panel for name, panel in episodes.groupby("phase")})
    summaries = [{"lag_assumption_minutes": lag, "phase": phase, "model": name, "train_n": len(train),
                  **score(rows.actual.to_numpy(), rows[name].to_numpy())}
                 for phase, rows in windows.items() for name in preds]
    episodes.assign(lag_assumption_minutes=lag).to_csv(output / f"lag{lag}_event_predictions.csv", index=False)
    forecasts.to_parquet(output / f"lag{lag}_all_predictions.parquet")
    return summaries


def original_test(panel, ledger, output):
    records = []
    for row in ledger.itertuples(index=False):
        raw = Path(row.raw_path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row.adder_sha256:
            raise ValueError(f"Original SCED source checksum mismatch for {row.adder_doc}")
        records.append(read_payload(raw).SystemLambda.iloc[0])
    source = ledger.assign(original_lambda=records)
    source["sced_at"] = source.run.astype("datetime64[ns, UTC]")
    source["posted_at"] = source.adder_posted.astype("datetime64[ns, UTC]")
    if source.sced_at.gt(source.posted_at).any():
        raise ValueError("Original SCED publication was before its execution")
    source = source.sort_values("posted_at")

    def recent(cutoff):
        points = pd.DataFrame({"cutoff": cutoff.astype("datetime64[ns, UTC]")})
        return pd.merge_asof(points, source[["sced_at", "posted_at", "original_lambda"]],
                             left_on="cutoff", right_on="posted_at", direction="backward",
                             tolerance=pd.Timedelta(minutes=10))

    panel = panel.sort_values("issue_at_utc").reset_index(drop=True)
    current = recent(panel.issue_at_utc)
    older = recent(panel.issue_at_utc-2*QUARTER)
    data = panel.assign(current_system_price=current.original_lambda, current_system_post=current.posted_at,
                        earlier_system_price=older.original_lambda, earlier_system_post=older.posted_at)
    data = data.dropna(subset=["current_system_price", "earlier_system_price"]).copy()
    if not (data.current_system_post.le(data.issue_at_utc)
            & data.earlier_system_post.le(data.issue_at_utc-2*QUARTER)
            & data.last_settlement_published.le(data.issue_at_utc)).all():
        raise ValueError("Post-cutoff system or settlement release entered the fixed rule")
    data["overlay"] = data.last_settlement + data.current_system_price - data.earlier_system_price
    event = pd.Timestamp("2026-11-11T06:00Z")
    next_day = event + pd.Timedelta(days=1)
    forward = next_day + pd.Timedelta(days=3)
    rows = []
    for split, phase, keep in (
        ("spike_day", "all", data.issue_at_utc.ge(event) & data.issue_at_utc.lt(next_day)),
        ("quiet", "all", data.issue_at_utc.ge(next_day) & data.issue_at_utc.lt(forward)),
        ("later", "all", data.issue_at_utc.ge(forward)),
        *(("spike_day", phase, mask) for phase, mask in event_phases(data).items()),
    ):
        test = data.loc[keep]
        for name in ("last_settlement", "sced_last", "prior_stress_rule", "overlay"):
            rows.append({"split": split, "phase": phase, "model": name,
                         **score(test.actual.to_numpy(), test[name].to_numpy())})
    pd.DataFrame(rows).to_csv(output / "original_publication_metrics.csv", index=False)
    data[["issue_at_utc", "actual", "current_system_price", "current_system_post", "earlier_system_price",
          "earlier_system_post", "last_settlement", "last_settlement_published", "sced_last",
          "prior_stress_rule", "overlay"]].to_csv(output / "original_publication_predictions.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "system", "hubs", "da", "original"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--market-panel", type=Path)
    parser.add_argument("--adder-ledger", type=Path)
    args = parser.parse_args()
    if bool(args.market_panel) != bool(args.adder_ledger):
        parser.error("Supply both --market-panel and --adder-ledger for original publication scoring")
    args.output.mkdir(parents=True, exist_ok=True)
    physical = archive(args.system)
    physical.to_parquet(args.output / "system_runs_2026.parquet", index=False)
    check_overlap(physical, args.original, args.output)
    hubs = pd.read_parquet(args.hubs)
    north = hubs.HB_NORTH.rename("price").rename_axis("delivery_start_utc").reset_index()
    design = price_design(north, 2)
    design["day_ahead"] = day_ahead(args.da).reindex(design.index.floor("h")).to_numpy()
    design["day_ahead_gap"] = design.day_ahead - design.lag_2
    panel, core, geo = make_panel(design, hubs)
    results = [row for lag in (1, 5) for row in experiment(panel, physical, lag, core+geo, args.output)]
    pd.DataFrame(results).to_csv(args.output / "metrics.csv", index=False)
    if args.market_panel:
        ledger = pd.read_csv(args.adder_ledger, parse_dates=["run", "adder_posted"], dtype={"adder_doc": str})
        original_test(pd.read_parquet(args.market_panel), ledger, args.output)
