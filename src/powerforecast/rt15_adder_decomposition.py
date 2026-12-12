"""Test whether explicitly forecasting the reliability adder helps price reversals."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from .paper_rt15 import price_design
from .paper_rt15_exogenous import day_ahead
from .paper_rt15_historical_hubs import event_cohorts, make_panel
from .rt15_experiment import score
from .rt15_peer_decomposition import event_quarters, paired
from .rt15_system_archive import PHYSICAL, PRICE
from .rt15_system_basis import CUTOFF, design, fit, system_quarter
from .rt_dispatch import QUARTER, TZ


def run(hub_file, reports_file, da_file, output):
    model_path = output / "models"
    model_path.mkdir(parents=True, exist_ok=True)
    hubs = pd.read_parquet(hub_file)
    reports = pd.read_parquet(reports_file)
    north = hubs.HB_NORTH.rename("price").rename_axis("delivery_start_utc").reset_index()
    base = price_design(north, 2)
    base["day_ahead"] = day_ahead(da_file).reindex(base.index.floor("h")).to_numpy()
    base["day_ahead_gap"] = base.day_ahead-base.lag_2
    base, core, geography = make_panel(base, hubs)
    system = system_quarter(hubs.index, reports)
    energy = system_quarter(hubs.index, reports.assign(energy_adder=0.))
    adder = (system-energy).round(8).clip(lower=0)
    events = event_cohorts(base.actual)
    rows, deltas, coverage, diagnostics = [], [], [], []
    base_columns = core + geography + PRICE + PHYSICAL + [
        "last_system_price", "older_system_price", "older_north_basis",
    ]
    targets = ["actual", "target_basis", "target_system", "target_energy", "target_adder"]
    features = base_columns + ["older_adder"]
    for minutes in (1, 5):
        panel = design(base, reports, system, minutes).assign(target_energy=energy, target_adder=adder)
        panel["older_adder"] = adder.reindex(panel.index-2*QUARTER).to_numpy()
        usable = panel.dropna(subset=features+targets)
        train = usable.loc[usable.index+2*QUARTER <= CUTOFF]
        test = usable.loc[usable.index >= CUTOFF]
        if not np.allclose(usable.target_energy+usable.target_adder, usable.target_system, atol=1e-6):
            raise ValueError("The target does not reconcile to the total system price")

        def predict(name, columns, target, anchor, training=train):
            return fit(training, test, columns, target, anchor, model_path/f"lag{minutes}_{name}.joblib.gz")

        system_price = predict("combined_system", base_columns, "target_system", "last_system_price")
        basis = predict("north_basis", base_columns, "target_basis", "older_north_basis")
        energy_forecast = predict("energy", features, "target_energy", "system_lambda")
        direct_adder = predict("adder", features, "target_adder", "energy_adder").clip(lower=0)
        positive = train.loc[train.target_adder.ge(.01)]
        positive_median = predict("positive_adder", features, "target_adder", "energy_adder",
                                  training=positive).clip(lower=0)
        classifier = LGBMClassifier(n_estimators=110, num_leaves=15, min_child_samples=48,
                                    n_jobs=1, verbosity=-1, random_state=17)
        classifier.fit(train[features], train.target_adder.ge(.01))
        probability = classifier.predict_proba(test[features])[:, 1]
        joblib.dump({"estimator": classifier, "features": features, "threshold": .5,
                     "last_training_delivery": train.index.max()},
                    model_path/f"lag{minutes}_adder_classifier.joblib.gz", compress=3)
        hurdle = positive_median.where(probability >= .5, 0.)
        stress = (test.last_system_price.ge(150) | test.lag_2.ge(150)
                  | (test.system_lambda_change+test.adder_change).abs().ge(50))
        prediction = test[targets].assign(
            fitted_system=system_price, fitted_base_basis=basis, fitted_energy=energy_forecast,
            carried_adder=test.energy_adder, fitted_adder=direct_adder, hurdle_adder=hurdle,
            adder_probability=probability, stress_at_issue=stress,
        )
        prediction = prediction.assign(
            two_part=system_price+basis,
            split_carry=energy_forecast+test.energy_adder+basis,
            split_median=energy_forecast+direct_adder+basis,
            split_hurdle=energy_forecast+hurdle+basis,
            split_median_in_stress=(energy_forecast+direct_adder).where(stress, system_price)+basis,
        )
        whole = event_quarters(prediction, events).merge(prediction.reset_index(names="quarter"),
                                                         on="quarter", validate="many_to_one")
        phases = events.loc[events.event_start.isin(whole.event_start)].merge(whole, on=["event_start", "quarter"])
        local_hour = prediction.index.tz_convert(TZ).hour
        cohorts = {"all": prediction, "evening": prediction.loc[(local_hour >= 19) & (local_hour < 22)],
                   "whole_events": whole, "above_200": prediction.loc[prediction.actual.gt(200)],
                   "substantial_adder": prediction.loc[prediction.target_adder.ge(10)]}
        cohorts.update(dict(list(phases.groupby("phase"))))
        names = ["two_part", "split_carry", "split_median", "split_hurdle", "split_median_in_stress"]
        for cohort, frame in cohorts.items():
            if frame.empty:
                continue
            for name in names:
                rows.append({"minutes": minutes, "cohort": cohort, "model": name,
                             **score(frame.actual.to_numpy(), frame[name].to_numpy())})
                if name != "two_part":
                    deltas.append(paired(frame, name, minutes, cohort))
        for cohort in ("all", "first_sub_200"):
            frame = cohorts[cohort]
            # Substitute observed values for diagnostics after scoring. Never feed them into a forecast.
            checks = {"fitted": frame.split_median,
                      "realized_adder": frame.fitted_energy+frame.target_adder+frame.fitted_base_basis,
                      "realized_energy": frame.target_energy+frame.fitted_adder+frame.fitted_base_basis}
            for name, point in checks.items():
                diagnostics.append({"minutes": minutes, "cohort": cohort, "substitution": name,
                                    "n": len(frame), "mae": point.sub(frame.actual).abs().mean()})
        prediction.to_parquet(output/f"lag{minutes}_predictions.parquet")
        phases.to_csv(output/f"lag{minutes}_phases.csv", index=False)
        realized = phases.pivot(index="event_start", columns="phase",
                                values=["target_energy", "target_adder", "target_basis", "actual"])
        changes = realized.xs("first_sub_200", axis=1, level=1)-realized.xs("peak", axis=1, level=1)
        changes.to_csv(output/f"lag{minutes}_peak_to_reversal_changes.csv")
        whole.to_csv(output/f"lag{minutes}_whole_events.csv", index=False)
        coverage.append({"minutes": minutes, "train_n": len(train), "test_n": len(test),
                         "positive_adder_training_rows": len(positive),
                         "last_training_delivery": train.index.max(), "first_test_delivery": test.index.min(),
                         "events": whole.event_start.nunique()})
    pd.DataFrame(rows).to_csv(output/"metrics.csv", index=False)
    pd.DataFrame(deltas).to_csv(output/"paired_errors.csv", index=False)
    pd.DataFrame(coverage).to_csv(output/"coverage.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(output/"retrospective_component_substitution.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hubs", "reports", "day-ahead", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.hubs, args.reports, args.day_ahead, args.output)
