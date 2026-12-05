"""Score frozen North Hub forecasts from a point-in-time feature CSV."""

import argparse
import gzip
import json
from pathlib import Path

from lightgbm import Booster
import numpy as np
import pandas as pd
import torch

from .rt15_sequence_research import Network, sequences

ISSUE = "issue_at_utc"
AVAILABILITY = "latest_input_available_at_utc"


def utc(values):
    stamps = values.map(pd.Timestamp)
    if not stamps.map(lambda x: pd.notna(x) and x.tzinfo is not None).all():
        raise ValueError("Input clocks must use explicit time-zone offsets")
    return pd.to_datetime(stamps, utc=True)


def predict(data, directory, delay, model):
    issue = utc(data[ISSUE])
    available = utc(data[AVAILABILITY])
    if (issue.gt(issue.dt.floor("15min")).any() or available.gt(issue).any()
            or issue.duplicated().any()):
        raise ValueError("Require unique quarter-hour issues and inputs available by issue time")
    frame = data.drop(columns=[ISSUE, AVAILABILITY]).set_axis(pd.DatetimeIndex(issue)).sort_index()
    families = ("lightgbm", "lstm") if model == "blend" else (model,)
    outputs = []
    for family in families:
        points = {}
        for part in ("system", "basis"):
            prefix = directory / f"lag{delay}_{family}_{part}"
            parameters = json.loads(prefix.with_suffix(".json").read_text())
            predictors = frame[parameters["features"]]
            if not np.isfinite(predictors.to_numpy()).all():
                raise ValueError("Forecast predictors must be finite")
            if family == "lightgbm":
                with gzip.open(prefix.with_suffix(".txt.gz"), "rt") as file:
                    estimator = Booster(model_str=file.read())
                changes = pd.Series(estimator.predict(predictors, num_threads=1), index=frame.index)
            else:
                length = parameters["history"]
                cube, valid = sequences(frame, parameters["features"], width=length)
                if not valid.any():
                    raise ValueError("LSTM inference requires eight consecutive issue rows")
                transformed = np.arcsinh((cube[valid]-parameters["input_center"])/parameters["input_scale"])
                network = Network("lstm", predictors.shape[1], length)
                with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as weights:
                    network.load_state_dict({name: torch.from_numpy(weights[name]) for name in weights.files})
                network.eval()
                with torch.inference_mode():
                    normalized = network(torch.tensor(transformed, dtype=torch.float32)).numpy()
                changes = pd.Series(
                    normalized*parameters["target_scale"]+parameters["target_center"], index=frame.index[valid]
                )
            points[part] = frame[parameters["anchor"]]+changes
        outputs.append(pd.DataFrame(points).dropna())
    common = outputs[0].index
    for output in outputs[1:]:
        common = common.intersection(output.index)
    if common.empty:
        raise ValueError("No issues have complete predictors and required history")
    joined = sum(output.loc[common] for output in outputs)/len(outputs)
    return joined.rename_axis(ISSUE).rename(columns={"system": "system_usd_per_mwh", "basis": "north_basis_usd_per_mwh"}).assign(
        north_hub_usd_per_mwh=joined.sum(axis=1), model=model, archive_dispatch_delay_minutes=delay
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("input", "models", "output"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--model", choices=("lightgbm", "lstm", "blend"), required=True)
    parser.add_argument("--delay", type=int, choices=(1, 5), required=True)
    args = parser.parse_args()
    forecasts = predict(pd.read_csv(args.input), args.models, args.delay, args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(args.output)
