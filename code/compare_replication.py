"""Compare newly run scores with the untouched local reference snapshot."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "work/replication"
REFERENCE = ROOT / "work/reference_results"


def main():
    state = json.loads((OUT / "run_status.json").read_text())
    completed = {r["stage"] for r in state["stages"] if r["status"] == "completed"}
    pairs = {
        "physical_prices":("reports/physical_price/metrics.csv", "reports/physical_price/metrics.csv", ["year","model"]),
        "physical_neural":("reports/physical_price/neural_metrics.csv", "reports/physical_price/neural_metrics.csv", ["year","model"]),
        "realtime":("reports/week2_realtime_rerun/metrics.csv", "reports/week2_realtime/metrics.csv", ["year","model"]),
        "ar_arma":("reports/ar_arma/metrics.csv", "reports/ar_arma/metrics.csv", ["split","model"]),
        "stochastic":("reports/stochastic/metrics.csv", "reports/stochastic/metrics.csv", ["model"]),
    }
    parts = []
    unmatched = []

    def compare(stage, current, reference, keys):
        merged = current.merge(reference, on=keys, how="outer", suffixes=("_local","_adi"), indicator=True, validate="one_to_one")
        for _, row in merged.iterrows():
            if row["_merge"] != "both":
                unmatched.append({"stage":stage, "model":row["model"], "presence":str(row["_merge"])})
                continue
            record = {"stage":stage, **{key:row[key] for key in keys}, "n_local":row.n_local,
                      "n_adi":row.n_adi, "same_sample_count":row.n_local == row.n_adi}
            for metric in ["mae","rmse","bias"]:
                record[metric+"_local"] = row[metric+"_local"]
                record[metric+"_adi"] = row[metric+"_adi"]
                record[metric+"_difference"] = row[metric+"_local"] - row[metric+"_adi"]
            record["matches_1e_6"] = record["same_sample_count"] and all(abs(record[k+"_difference"]) <= 1e-6 for k in ["mae","rmse","bias"])
            parts.append(record)

    for stage, (current, reference, keys) in pairs.items():
        if stage in completed:
            compare(stage, pd.read_csv(ROOT/current), pd.read_csv(REFERENCE/reference), keys)
    if {"da2026_tabular","da2026_neural"}.issubset(completed):
        from powerforecast.benchmark import score
        folder = ROOT / "reports/physical_price/final2026"
        predictions = pd.concat([pd.read_csv(folder/"tabular_predictions_before_prices.csv"),
                                 pd.read_csv(folder/"neural_predictions_before_prices.csv")], ignore_index=True)
        truth = pd.read_csv(ROOT/"data/evaluation_inputs/da_2026/targets.csv")
        predictions = predictions.merge(truth, on="delivery_start_utc", validate="many_to_one")
        current = pd.DataFrame([{"model":name, **score(g.da_price.to_numpy(),g.prediction.to_numpy(),
                                                      g.lower90.to_numpy(),g.upper90.to_numpy())}
                                for name,g in predictions.groupby("model")])
        current.to_csv(OUT/"da2026_rerun_metrics.csv",index=False)
        compare("da2026", current, pd.read_csv(REFERENCE/"reports/physical_price/final2026/metrics.csv"), ["model"])
    result = pd.DataFrame(parts)
    result.to_csv(OUT/"model_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(unmatched, columns=["stage","model","presence"]).to_csv(OUT/"unmatched_results.csv", index=False)
    summary = result.groupby("stage").agg(rows=("model","size"), matching_rows=("matches_1e_6","sum"),
                    max_mae_difference=("mae_difference",lambda x:x.abs().max()), same_sample_count=("same_sample_count","all"))
    summary.to_csv(OUT/"comparison_summary.csv")
    text = ["# Model replication", "", "Scores below are newly rerun; reference scores were backed up before fitting.",
            "Retained model implementations, parameters and model-library versions were preserved. Windows/native runtimes can differ from the original macOS environment.",
            "All 2025/2026 outcomes are already known; this is a replication, not a fresh holdout.", "", "## Stage status", ""]
    for row in state["stages"]:
        text.append(f"- {row['stage']}: {row['status']}" + ("; " + ", ".join(row["missing"]) if "missing" in row else ""))
    text += ["", "## Comparison", "", "| Stage | Score rows | Match within 1e-6 | Largest absolute MAE difference | Same count |",
             "|---|---:|---:|---:|---|"]
    for name,row in summary.iterrows():
        text.append(f"| {name} | {int(row.rows)} | {int(row.matching_rows)} | {row.max_mae_difference:.6f} | {row.same_sample_count} |")
    text += ["", "Differences are reported, not tuned away. Missing raw component-training archives are not replaced with future actuals.",
             "The retained models and parameters are unchanged; unused helper branches were removed. Scoped checks are recorded in verification.json. Model-library versions match, while Python patch/platform differ.",
             "Each stage log and any per-model failure table must also be checked; a completed script may contain individual failed candidates.",
             "See model_comparison.csv for MAE/RMSE/bias and sample counts; the main price unit is USD/MWh, power-target errors are MW."]
    (OUT/"COMPARISON.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    print(summary.to_string())


if __name__ == "__main__":
    main()
