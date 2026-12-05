"""Check corrected prior settlements and test them on matched future quarters."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .rt15_experiment import score
from .rt15_geography import BASIS, CORE, SHARED
from .rt15_prior_quarter import combine_sced_adders, dispatch_history, estimate
from .rt15_sequence_research import event_phases
from .rt_dispatch import QUARTER

MARKET = list(dict.fromkeys(CORE + SHARED + BASIS))
FEATURES = ["prior_lmp", "prior_lmp_gap", "prior_lmp_range"]
ADDER = ["prior_settlement_proxy", "prior_energy_adder", "last_energy_adder", "prior_corrected_gap"]


def assemble(panel, dispatch, ledger):
    raw = estimate(panel.issue_at_utc, dispatch)
    corrected = estimate(panel.issue_at_utc, combine_sced_adders(dispatch, ledger))
    raw = raw.rename(columns={
        "previous_dispatch_proxy": "prior_lmp", "previous_dispatch_vs_latest": "prior_lmp_gap",
        "previous_dispatch_range": "prior_lmp_range", "previous_dispatch_last": "prior_lmp_last",
    })
    corrected["component_sced_docs"] = corrected.proxy_run_docs.map(
        lambda IDs: ",".join(pair.split("+")[0] for pair in IDs.split(",")))
    corrected = corrected.rename(columns={
        "previous_dispatch_proxy": "prior_settlement_proxy",
        "previous_dispatch_vs_latest": "prior_corrected_gap",
        "previous_dispatch_last": "latest_corrected_lmp",
        "proxy_latest_post": "corrected_latest_post",
        "proxy_run_docs": "corrected_run_docs", "proxy_run_hashes": "corrected_run_hashes",
    })
    selected = ["issue_at_utc", "component_sced_docs", "prior_settlement_proxy", "prior_corrected_gap",
                "latest_corrected_lmp", "corrected_latest_post", "corrected_run_docs", "corrected_run_hashes"]
    matched = raw.merge(corrected[selected], on="issue_at_utc", validate="one_to_one")
    matched = matched.loc[matched.proxy_run_docs.eq(matched.component_sced_docs)].copy()
    if not matched.corrected_latest_post.le(matched.issue_at_utc).all():
        raise ValueError("A dispatch reliability adder was unavailable")
    matched["prior_energy_adder"] = matched.prior_settlement_proxy - matched.prior_lmp
    matched["last_energy_adder"] = matched.latest_corrected_lmp - matched.prior_lmp_last
    data = panel.merge(matched, on="issue_at_utc", how="left", validate="one_to_one")
    preceding = panel.set_index("issue_at_utc").actual.reindex(panel.issue_at_utc-QUARTER)
    data["previous_settled_price_for_diagnosis"] = preceding.to_numpy()
    return data


def evaluate(data, output):
    spike = pd.Timestamp("2026-11-11T06:00Z")
    quiet = spike + pd.Timedelta(days=1)
    later = quiet + pd.Timedelta(days=3)
    available = data.corrected_latest_post.notna()
    train = data.loc[available & data.issue_at_utc.lt(quiet) & data.actual_published_at.le(quiet)]
    windows = {
        "spike_fixed_rules": data.issue_at_utc.ge(spike) & data.issue_at_utc.lt(quiet),
        "quiet": data.issue_at_utc.ge(quiet) & data.issue_at_utc.lt(later),
        "later_no_refit": data.issue_at_utc.ge(later),
    }
    models = {}
    for tag, columns in (("market", MARKET), ("with_prior_lmp", MARKET + FEATURES),
                         ("with_true_adder_proxy", MARKET + FEATURES + ADDER)):
        for family, model in (
            ("median_linear", make_pipeline(StandardScaler(), QuantileRegressor(alpha=.03))),
            ("lightgbm", LGBMRegressor(objective="quantile", alpha=.5, n_estimators=60,
                                       num_leaves=7, min_child_samples=8, verbosity=-1,
                                       n_jobs=1, random_state=2026)),
        ):
            key = f"{family}_{tag}"
            model.fit(train[columns], train.actual-train.sced_last)
            models[key] = (model, columns)
            joblib.dump({"estimator": model, "features": columns, "anchor": "sced_last",
                         "training_label_last_release": str(train.actual_published_at.max())},
                        output / f"{key}.joblib.gz", compress=3)
    logs, predictions = [], []
    for split, window in windows.items():
        test = data.loc[available & window].copy()
        forecasts = {"latest_dispatch": test.sced_last, "latest_dispatch_plus_adder": test.latest_corrected_lmp,
                     "prior_lmp": test.prior_lmp, "prior_corrected_price": test.prior_settlement_proxy,
                     "stress_rule": test.prior_stress_rule,
                     "stress_plus_latest_adder": test.prior_stress_rule + test.last_energy_adder,
                     "stress_plus_average_adder": test.prior_stress_rule + test.prior_energy_adder}
        if split != "spike_fixed_rules":
            for key, (model, features) in models.items():
                forecasts[key] = test.sced_last + model.predict(test[features])
        phases = {"all": pd.Series(True, index=test.index)}
        if split == "spike_fixed_rules":
            phases.update({key: mask.reindex(test.index)
                           for key, mask in event_phases(data.loc[window]).items()})
        for phase, keep in phases.items():
            if not keep.any():
                continue
            for name, pred in forecasts.items():
                logs.append({"split": split, "phase": phase, "model": name, "target_n": int(window.sum()),
                             "train_n": len(train) if name in models else 0,
                             **score(test.loc[keep, "actual"].to_numpy(), np.asarray(pred[keep]))})
        slices = ["issue_at_utc", "actual", "corrected_latest_post", "last_energy_adder", "prior_energy_adder"]
        values = test[slices].assign(split=split, **forecasts)
        predictions.append(values)
    pd.DataFrame(logs).to_csv(output / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "predictions.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("panel", "ledger", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--dispatch", type=Path, required=True, nargs="+")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ledger = pd.read_csv(args.ledger, parse_dates=["run", "adder_posted"], dtype={"adder_doc": str})
    data = assemble(pd.read_parquet(args.panel), dispatch_history(args.dispatch), ledger)
    data.to_parquet(args.output / "admitted_inputs.parquet", index=False)
    evaluate(data, args.output)
