"""Test a chronological paper-style baseline at the chart-selected ERCOT node proxy."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

from .paper_rt15 import price_design
from .paper_rt15_historical_hubs import event_cohorts
from .paper_rt15_reserve_tail import complete_events
from .rt15_experiment import score
from .rt15_system_basis import fit
from .rt_dispatch import QUARTER, TZ

NODES = ["AMI_AMISTAG1", "AMI_AMISTAG2", "MSQT1_8", "NEWARK"]
BOUNDARY = pd.Timestamp("2015-01-01", tz=TZ).tz_convert("UTC")


def load_year(path):
    frame = pd.read_csv(path, usecols=lambda col: not col or col.startswith("Unnamed") or col in NODES, index_col=0)
    index = pd.DatetimeIndex(pd.to_datetime(frame.index, utc=True))
    if not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError(f"Invalid five-minute grid in {path.name}")
    return frame.set_axis(index)


def missing_row_bound(averaged):
    """Give the greatest possible mean shift from deleting up to 1% of rows."""
    rows = []
    for column in averaged:
        values = np.sort(averaged[column].dropna().to_numpy())[::-1]
        n = len(values)
        allowed = n // 100
        remaining = (values.sum()-np.r_[0., values.cumsum()[:-1]]) / np.arange(n, 0, -1)
        possible = np.flatnonzero(remaining <= 20.155)
        required = int(possible[0]) if possible.size else None
        rows.append({"node": column, "n": n, "original_mean": remaining[0],
                     "rows_removed_at_one_percent": allowed, "lowest_mean_after_one_percent_removal": remaining[allowed],
                     "minimum_rows_to_reach_published_mean_upper_rounding": required,
                     "minimum_fraction_to_reach_published_mean_upper_rounding": required/n if required is not None else None})
    return pd.DataFrame(rows)


def run(folder):
    raw = pd.concat([load_year(folder / f"ercot-lmp-rt-{year}.gz") for year in (2014, 2015)], verify_integrity=True)
    groups = raw.resample("15min")
    averaged = groups.mean().where(groups.count().eq(3))
    missing_row_bound(averaged).to_csv(folder / "candidate_missing_row_bounds.csv", index=False)
    stats = []
    for name, series in (("five_minute", raw), ("quarter_average", averaged)):
        for column in series:
            value = series[column]
            stats.append({"node": column, "aggregation": name, "n": value.count(), "mean": value.mean(),
                          "sd": value.std(), "maximum": value.max(), "maximum_at_utc": value.idxmax()})
    pd.DataFrame(stats).to_csv(folder / "candidate_two_year_statistics.csv", index=False)
    if not raw[NODES[0]].equals(raw[NODES[1]]):
        raise ValueError("Amistad aliases no longer identical")
    selected = averaged[NODES[0]]
    frame = price_design(selected.rename("price").rename_axis("delivery_start_utc").reset_index(), 2)
    frame["three_sample_reference"] = raw[NODES[0]].reindex(frame.index-pd.Timedelta(minutes=5)).to_numpy()
    frame["latest_five_minute_change"] = (frame.three_sample_reference
                                           - raw[NODES[0]].reindex(frame.index-pd.Timedelta(minutes=10)).to_numpy())
    frame["latest_five_minute_gap"] = frame.three_sample_reference - frame.lag_2
    core = [c for c in frame if c.startswith("lag_")] + ["minute_of_day", "weekday", "month"]
    augmented = core + ["three_sample_reference", "latest_five_minute_change", "latest_five_minute_gap"]
    frame = frame.dropna(subset=augmented+["actual"])
    train = frame.loc[frame.index+2*QUARTER <= BOUNDARY]
    test = frame.loc[frame.index >= BOUNDARY]
    forecasts = {"older_quarter": test.lag_2, "last_five_minute_lmp": test.three_sample_reference}
    estimators = (("bagged_60_older_price", RandomForestRegressor(n_estimators=60, bootstrap=True, max_features=1.,
                                                          n_jobs=3, random_state=17), core, None),
                  ("robust_five_minute_change", make_pipeline(RobustScaler(), HuberRegressor(max_iter=1000)),
                   augmented, "three_sample_reference"))
    model_dir = folder / "models"
    model_dir.mkdir(exist_ok=True)
    for label, model, cols, reference in estimators:
        target = train.actual if reference is None else train.actual-train[reference]
        model.fit(train[cols], target)
        forecast = model.predict(test[cols])
        forecasts[label] = forecast if reference is None else test[reference]+forecast
        joblib.dump({"estimator": model, "fields": cols, "anchor": reference, "node_alias": NODES[0],
                     "training_last_delivery": train.index.max()}, model_dir / f"{label}.joblib.gz", compress=3)
    for label, cols, reference in (("tree_quarter_prices", core, "lag_2"),
                                   ("tree_five_minute_reference", augmented, "three_sample_reference")):
        forecasts[label] = fit(train, test, cols, "actual", reference, model_dir / f"{label}.joblib.gz")
    result = test[["actual"]].assign(**forecasts)
    episodes = event_cohorts(selected)
    events = complete_events(episodes.loc[episodes.event_start.ge(BOUNDARY)], result.index)
    cases = events.merge(result.reset_index(names="quarter"), on="quarter", validate="many_to_one")
    windows = {"all": result, "above_200": result.loc[result.actual.gt(200)], **dict(list(cases.groupby("phase")))}
    rows = [{"window": window, "model": name, "train_n": len(train), "complete_events": events.event_start.nunique(),
             **score(data.actual.to_numpy(), data[name].to_numpy())}
            for window, data in windows.items() if len(data) for name in forecasts]
    pd.DataFrame(rows).to_csv(folder / "amistad_proxy_metrics.csv", index=False)
    result.to_parquet(folder / "amistad_proxy_predictions.parquet")
    cases.to_csv(folder / "amistad_proxy_events.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    run(parser.parse_args().folder)
