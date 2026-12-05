"""Freeze and evaluate the North-only reversal models for local shadow forecasts."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import joblib
import pandas as pd

from . import rt15_dispatch_reference, rt15_five_minute_curve, rt15_reversal_confirmation, rt15_system_basis
from .rt15_dispatch_reference import NORTH_FEATURES, RAW_FIELDS, inputs
from .rt15_five_minute_curve import STEPS, falling_dispatch
from .rt15_geography import settlement_ledger
from .rt15_reversal_confirmation import candidates

DELAYS = (1, 5)
BUNDLES = {"north_basis": "old_system_basis", "system_quarter": "current",
           **{step+"_more_weight_on_drops": "current" for step in STEPS}}
VARIANTS = ["quarter_components", "gated_drop_curve", "require_low_lookahead", "veto_high_lookahead",
            "veto_unconfirmed_high"]


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def recipe_hashes():
    modules = (rt15_dispatch_reference, rt15_five_minute_curve, rt15_reversal_confirmation, rt15_system_basis)
    paths = [Path(m.__file__) for m in modules] + [Path(__file__)]
    return {path.name: sha(path.read_bytes()) for path in paths}


def freeze(model_root, manifest):
    entries = {}
    for delay in DELAYS:
        for name in BUNDLES:
            path = model_root / f"delay_{delay}min" / f"{name}.joblib.gz"
            entries[f"{delay}/{name}"] = {"file": str(path.resolve()), "sha256": sha(path.read_bytes())}
    record = {"models": entries, "recipe_sha256": recipe_hashes()}
    # Freeze once for a prospective cohort. New candidates get a separate file.
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("x") as stream:
        json.dump(record, stream, indent=2)


def predict(frame, files, delay):
    result = {}
    for name, anchor in BUNDLES.items():
        info = files[f"{delay}/{name}"]
        data = Path(info["file"]).read_bytes()
        if sha(data) != info["sha256"]:
            raise ValueError(f"Frozen model checksum mismatch: {name}")
        payload = joblib.load(BytesIO(data))
        if (payload["features"] != NORTH_FEATURES or payload["anchor"] != anchor
                or pd.Timestamp(payload["last_training_delivery"]) >= frame.index[0]):
            raise ValueError(f"Frozen model is incompatible with the forecast cutoff: {name}")
        result[name] = float(payload["estimator"].predict(frame[NORTH_FEATURES])[0] + frame[anchor].iloc[0])
    return result


def curve_forecast(folder, issue, market, manifest):
    raw_manifest = manifest.read_bytes()
    spec = json.loads(raw_manifest)
    if recipe_hashes() != spec["recipe_sha256"]:
        raise ValueError("Frozen prediction recipe changed")
    data = pd.read_parquet(folder/"adders_signals.parquet")
    data = data.loc[data.published_at_utc.le(issue)]
    dispatch = data.rename(columns=RAW_FIELDS | {"sced_time_utc": "run", "published_at_utc": "published",
                                                "document_id": "doc", "sha256": "sha"}).sort_values(
                                                    "published").drop_duplicates("run")
    settlements = settlement_ledger(folder/"curve_settlement").set_index("issue_at_utc").sort_index()
    values = {}
    sources = []
    for row in dispatch.itertuples(index=False):
        sources.append({"kind": "adders", "file": f"adders/{row.doc}.zip", "sha256": row.sha,
                        "published": row.published})
    for row in settlements.itertuples():
        sources.append({"kind": "older_settlement", "file": f"curve_settlement/raw/{row.settlement_doc_id}.zip",
                        "sha256": row.settlement_sha256, "published": row.settlement_posted})
    for delay in DELAYS:
        frame = inputs(pd.DatetimeIndex([issue]), dispatch, settlements, delay, use_peers=False, inference=True)
        if frame.empty:
            continue
        estimated = predict(frame, spec["models"], delay)
        quarter = estimated["system_quarter"]+estimated["north_basis"]
        lowered = (sum(estimated[step+"_more_weight_on_drops"] for step in STEPS) / 3
                   + estimated["north_basis"])
        predictions = candidates(pd.DataFrame({
            "quarter_components": [quarter],
            "gated_drop_curve": [lowered if falling_dispatch(frame).iloc[0] else quarter],
            "outlook": [market["north_rtd"]], "outlook_revision": [market["north_rtd_revision"]],
        }))
        values.update({f"curve_{delay}min_{name}": float(predictions[name].iloc[0]) for name in VARIANTS})
    if not values:
        raise ValueError("No cutoff had complete pre-issue inputs for the frozen curve")
    return values, {"manifest_sha256": sha(raw_manifest), "models": spec["models"], "sources": sources}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    params = parser.parse_args()
    freeze(params.models, params.freeze)
