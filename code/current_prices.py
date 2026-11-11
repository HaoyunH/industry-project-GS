"""Run the current DA/RT pipeline with summed regional load forecasts."""
from pathlib import Path
import json
import os
import subprocess
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports/regional_sum"


def final_scores():
    from powerforecast.benchmark import score
    folder = OUT / "da"
    values = pd.concat([pd.read_csv(folder / "final_tabular.csv"), pd.read_csv(folder / "final_neural.csv")])
    truth = pd.read_csv(ROOT / "data/evaluation_inputs/da_2026/targets.csv")
    values = values.merge(truth, on="delivery_start_utc", validate="many_to_one").rename(columns={"da_price": "actual"})
    values.to_csv(folder / "final2026_predictions.csv", index=False)
    metrics = [{"model": name, **score(g.actual.to_numpy(), g.prediction.to_numpy(), g.lower90.to_numpy(), g.upper90.to_numpy())}
               for name, g in values.groupby("model")]
    pd.DataFrame(metrics).to_csv(folder / "final2026_metrics.csv", index=False)
    (OUT / "run.json").write_text(json.dumps({"load_input": "sum_of_eight_regional_forecasts",
        "load_forecasts": "data/feature_store/regional_load_forecasts.parquet",
        "renewables": "Existing own OOF forecasts retained for historical replication; not an ERCOT-vintage desk backtest.",
        "evaluation": "2025 development; 2026 DA is a known historical replay, not a fresh locked test."}, indent=2))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    env = os.environ | {"USE_REGIONAL_HISTORY": "1", "LOAD_FORECAST_MODE": "regional_sum",
        "DA_OUTPUT": str(OUT / "da"), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8",
        "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    jobs = [(stage, ["da_temperature.py", "--stage", stage]) for stage in ["prices", "neural", "final_tabular", "final_neural"]]
    jobs += [("rt", ["scripts/week2/run_extension.py", str(ROOT), str(OUT / "rt")])]
    for name, command in jobs:
        print(name, "START", flush=True)
        with (OUT / (name + ".log")).open("w", encoding="utf-8") as stream:
            subprocess.run([sys.executable] + command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        print(name, "DONE", flush=True)
    final_scores()
