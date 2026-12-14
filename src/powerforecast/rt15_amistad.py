"""Compare timestamped 15-minute forecasts at the current Amistad resource node."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .paper_rt15_node_identity import scan
from .paper_rt15_reserve_tail import complete_events
from .rt15_curve_results import closed_episodes
from .rt15_experiment import score
from .rt15_geography import read_checked
from .rt_dispatch import FIVE, QUARTER, time_utc

NODE, HUB = "AMISTAD_ALL", "HB_NORTH"
FEATURES = ("local_basis", "local_change", "local_outlook_gap", "local_curve", "north_outlook_gap",
            "settlement_gap", "sin_hour", "cos_hour")
TEST_START = pd.Timestamp("2026-11-16T06:00Z")


def read_clocked(roots, product, points=(NODE, HUB)):
    frames = []
    for root in roots:
        parquet = root/f"{product}_north.parquet"
        if parquet.is_file():
            frames.append(pd.read_parquet(parquet).assign(root=root))
    reference = pd.concat(frames, ignore_index=True)
    if reference.groupby("doc_id")[["published", "run", "sha256"]].nunique().gt(1).any().any():
        raise ValueError("Conflicting source release metadata")
    runs = []
    for doc, known in reference.groupby("doc_id"):
        meta = known.iloc[0]
        path = meta.root/product/f"{doc}.zip"
        if meta.run > meta.published:
            raise ValueError("Market source predates the run")
        raw = read_checked(path, meta.sha256)
        rows = raw.loc[raw.SettlementPoint.isin(points)].copy()
        clock = "SCEDTimestamp" if product == "sced" else "RTDTimestamp"
        if rows[[clock, "RepeatedHourFlag"]].drop_duplicates().shape[0] != 1:
            raise ValueError("Selected node and hub have different runs")
        if time_utc(rows[clock].iloc[0], rows.RepeatedHourFlag.iloc[0]) != meta.run:
            raise ValueError("Original run differs from the clock ledger")
        if product == "sced":
            rows["ending"] = meta.run
        else:
            rows["ending"] = [time_utc(t, flag) for t, flag in
                              rows[["IntervalEnding", "IntervalRepeatedHourFlag"]].itertuples(index=False, name=None)]
        values = rows.pivot(index="ending", columns="SettlementPoint", values="LMP").sort_index()
        if not np.allclose(values[HUB].reindex(known.ending), known.lmp):
            raise ValueError("Original hub prices differ from the cached reference")
        values = values.reindex(columns=points)
        runs.append(values.assign(published=meta.published, run=meta.run, doc_id=doc, sha256=meta.sha256))
    return pd.concat(runs).reset_index().sort_values("published")


def design(actual, dispatch, outlook, buffer):
    forecasts = []
    for issue, target in actual.iterrows():
        cutoff = issue-pd.Timedelta(minutes=buffer)
        sced = dispatch.loc[dispatch.published.le(cutoff) & dispatch.run.ge(issue-QUARTER)]
        sced = sced.sort_values("run").drop_duplicates("run", keep="last").dropna(subset=[NODE, HUB])
        old = actual.loc[actual.label_posted.le(cutoff) & (actual.index < issue)]
        if sced.empty or old.empty or old.index[-1] < issue-4*QUARTER:
            continue
        tick = sced.iloc[-1]
        previous = sced.iloc[-2] if len(sced) >= 2 else None
        ends = pd.date_range(issue+FIVE, periods=3, freq=FIVE)
        pool = outlook.loc[outlook.published.between(issue-QUARTER, cutoff) & outlook.ending.isin(ends)]
        eligible = []
        for _, group in pool.groupby(["run", "published"], sort=False):
            curve = group.set_index("ending").reindex(ends)
            if curve[[NODE, HUB]].notna().all().all():
                eligible.append(curve)
        details = {key: np.nan for key in ("local_outlook", "local_curve", "local_outlook_gap", "north_outlook_gap")}
        if len(eligible) >= 2:
            older = eligible[-2]
            details.update(earlier_outlook=older[NODE].mean(), earlier_outlook_doc=older.doc_id.iloc[0],
                           earlier_outlook_hash=older.sha256.iloc[0], earlier_outlook_posted=older.published.iloc[0])
        if eligible:
            latest = eligible[-1]
            first, _, last = latest[NODE]
            local = latest[NODE].mean()
            details.update(local_outlook=local, local_curve=last-first, local_outlook_gap=local-tick[NODE],
                           north_outlook_gap=latest[HUB].mean()-tick[HUB], outlook_doc=latest.doc_id.iloc[0],
                           outlook_hash=latest.sha256.iloc[0], outlook_posted=latest.published.iloc[0])
        angle = 2*np.pi*(issue.hour+issue.minute/60)/24
        forecasts.append({"issue_at_utc": issue, "cutoff": cutoff, "actual": target[NODE],
                          "actual_posted": target.label_posted, "actual_doc": target.label_doc,
                          "actual_hash": target.label_hash, "north_actual": target[HUB],
                          "local_settlement": old.iloc[-1][NODE], "lag_posted": old.label_posted.iloc[-1],
                          "lag_doc": old.label_doc.iloc[-1], "lag_hash": old.label_hash.iloc[-1],
                          "lag_delivery": old.index[-1], "local_dispatch": tick[NODE],
                          "north_dispatch": tick[HUB], "dispatch_posted": tick.published, "dispatch_doc": tick.doc_id,
                          "dispatch_hash": tick.sha256, "local_basis": tick[NODE]-tick[HUB],
                          "local_change": tick[NODE]-previous[NODE] if previous is not None else np.nan,
                          "previous_dispatch_posted": previous.published if previous is not None else pd.NaT,
                          "previous_dispatch_doc": previous.doc_id if previous is not None else None,
                          "previous_dispatch_hash": previous.sha256 if previous is not None else None,
                          "settlement_gap": old.iloc[-1][NODE]-tick[NODE], "sin_hour": np.sin(angle),
                          "cos_hour": np.cos(angle), **details})
    return pd.DataFrame(forecasts).set_index("issue_at_utc").sort_index()


def load_inputs(roots, settlement_roots):
    blocks = [scan(root)[0] for root in settlement_roots]
    ledger = pd.concat(blocks, ignore_index=True).sort_values("published_at_utc")
    ledger = ledger.drop_duplicates(["delivery_start_utc", "point"])
    actual = ledger.pivot(index="delivery_start_utc", columns="point", values="price")[[NODE, HUB]].dropna()
    meta = ledger.loc[ledger.point.eq(NODE)].set_index("delivery_start_utc")
    actual = actual.assign(label_posted=meta.published_at_utc, label_doc=meta.document_id, label_hash=meta.sha256)
    return actual, read_clocked(roots, "sced"), read_clocked(roots, "rtd")


def run(roots, settlement_roots, output):
    actual, dispatch, outlook = load_inputs(roots, settlement_roots)
    phases = closed_episodes(actual[NODE])
    metrics, panels, coverage = [], [], []
    for buffer in (0, 5):
        panel = design(actual, dispatch, outlook, buffer)
        train = panel.loc[(panel.index < TEST_START) & panel.actual_posted.le(TEST_START)].dropna(subset=FEATURES)
        dispatch_test = panel.loc[panel.index >= TEST_START]
        test = dispatch_test.dropna(subset=FEATURES).copy()
        if not train.empty and not test.empty:
            x = train[list(FEATURES)]
            residual = train.actual-train.local_dispatch
            for name, model in (("ridge_change", make_pipeline(StandardScaler(), Ridge(alpha=25.))),
                                ("tree_change", LGBMRegressor(n_estimators=50, num_leaves=7, min_child_samples=15,
                                                              n_jobs=1, verbosity=-1, random_state=17))):
                model.fit(x, residual)
                test[name] = test.local_dispatch+model.predict(test[list(FEATURES)])
        coverage.append({"buffer": buffer, "training": len(train), "training_high": int(train.actual.gt(200).sum()),
                         "last_training_label": train.actual_posted.max(), "dispatch_test": len(dispatch_test),
                         "all_inputs_test": len(test)})
        for label, sample, names in (
            ("dispatch_inputs", dispatch_test, ("local_settlement", "north_dispatch", "local_dispatch")),
            ("all_inputs", test, ("local_settlement", "north_dispatch", "local_dispatch", "local_outlook",
                                  "ridge_change", "tree_change")),
        ):
            if sample.empty:
                continue
            accepted = complete_events(phases, sample.index) if not phases.empty else phases
            periods = [stamp for onset, points in accepted.groupby("event_start")
                       for stamp in pd.date_range(onset, points.quarter.max(), freq=QUARTER)]
            cohorts = {"all": sample, "above_200": sample.loc[sample.actual.gt(200)],
                       "whole_events": sample.loc[periods],
                       **{phase: sample.loc[points.quarter] for phase, points in accepted.groupby("phase")}}
            for cohort, frame in cohorts.items():
                if not frame.empty:
                    metrics.extend({"buffer": buffer, "sample": label, "cohort": cohort, "model": name,
                                    **score(frame.actual.to_numpy(), frame[name].to_numpy())}
                                   for name in names if name in frame.columns)
            panels.append(sample.assign(buffer=buffer, sample=label).reset_index())
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(output/"metrics.csv", index=False)
    pd.DataFrame(coverage).to_csv(output/"coverage.csv", index=False)
    pd.concat(panels, ignore_index=True).to_parquet(output/"predictions.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", nargs="+", required=True, type=Path)
    parser.add_argument("--live-root", type=Path)
    parser.add_argument("--settlements", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    roots = args.market + (sorted(args.live_root.iterdir()) if args.live_root else [])
    run(roots, args.settlements, args.output)
