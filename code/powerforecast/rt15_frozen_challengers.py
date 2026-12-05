"""Compare models fitted before Nov 12 on matched later original-publication rows."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from .rt15_experiment import score
from .rt15_production import timing, design
from .rt15_sequence_research import STRESS, Network, sequences
from .rt_grid_signals import join_signals, spatial

CONTROL = ["last_settlement", "sced_last", "frozen_change", "prior_stress_rule"]


def run(cache, models, output):
    torch.set_num_threads(1)
    frame = pd.read_csv(cache / "predictions.csv")
    for name in ["issue_at_utc", "sced_published", "rtd_published", "last_settlement_published",
                 "adders_published_at_utc", "rtd_earlier_posted", "rtd_latest_posted"]:
        frame[name] = pd.to_datetime(frame[name], utc=True).astype("datetime64[ns, UTC]")
    frame = frame.drop(columns=[name for name in frame if name.startswith(
        ("load_", "wind_", "solar_", "adequacy_"))])
    physical = pd.read_parquet(cache / "physical/admitted_inputs.parquet")
    frame = frame.merge(physical, on="issue_at_utc", validate="one_to_one")
    frame, _ = join_signals(frame, spatial(cache, cache), "hubs")
    frame, _ = join_signals(frame, pd.read_parquet(cache / "capacity_signals.parquet"), "capacity")
    timing(frame)
    has_revision = frame.rtd_latest_posted.notna()
    if not (frame.loc[has_revision, "rtd_latest_posted"].eq(frame.loc[has_revision, "rtd_published"])
            & frame.loc[has_revision, "rtd_earlier_posted"].lt(frame.loc[has_revision, "rtd_latest_posted"])).all():
        raise ValueError("Revision vintages fail original report validation")
    for name in ("capacity", "hubs"):
        posted = frame[f"{name}_published_at_utc"]
        if posted.dropna().gt(frame.issue_at_utc.loc[posted.notna()]).any():
            raise ValueError(f"Future signal {name}")
    x = design(frame).join(frame[STRESS]).assign(rtd_update=frame.rtd_update.fillna(0),
                                                rtd_update_available=has_revision.astype(float))
    x.index = pd.DatetimeIndex(frame.issue_at_utc)
    _, admitted = sequences(x, list(x))
    saved = frame.loc[admitted, ["issue_at_utc", "actual", *CONTROL]].copy()
    if saved.empty:
        raise ValueError("No matched prediction rows")
    tabular = ["median_linear_price", "median_linear_price_with_revisions",
               "lightgbm_all", "lightgbm_all_with_revisions"]
    neural = ["lstm_price", "lstm_price_with_revisions", "lstm_all", "lstm_all_with_revisions"]
    for name in tabular + neural:
        if name in tabular:
            model = joblib.load(models / f"{name}.joblib.gz")
        else:
            model = torch.load(models / f"{name}.pt", weights_only=False, map_location="cpu")
        if pd.Timestamp(model["training_max_publication"]) >= saved.issue_at_utc.min():
            raise ValueError("Model fitted on settlements from held-out window")
        cols = model["features"]
        if name in tabular:
            prediction = model["estimator"].predict(model["scaler"].transform(x[cols].iloc[admitted]))
        else:
            cube, _ = sequences(x, cols, model["history"])
            scaled = (cube[admitted] - model["center"]) / model["scale"]
            net = Network("lstm", len(cols), model["history"])
            net.load_state_dict(model["weights"])
            net.eval()
            with torch.inference_mode():
                prediction = (net(torch.tensor(scaled, dtype=torch.float32)).numpy()
                              * model["target_scale"] + model["target_center"])
        saved[name] = saved.sced_last.to_numpy() + prediction
    metrics = pd.DataFrame([{"model": name, **score(saved.actual.to_numpy(), saved[name].to_numpy())}
                            for name in CONTROL + tabular + neural])
    output.mkdir(parents=True, exist_ok=True)
    saved.to_csv(output / "frozen_challenger_predictions.csv", index=False)
    metrics.to_csv(output / "frozen_challenger_metrics.csv", index=False)
    print(metrics.sort_values("mae").round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("cache", "models", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    run(**vars(parser.parse_args()))
