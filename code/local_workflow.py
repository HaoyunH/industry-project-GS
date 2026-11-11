"""Entry points for the Week 2 main-slide models."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys

CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
DATA = PROJECT / "data"

STAGES = {
    "physical_prices": (["da_temperature.py", "--stage", "prices"], ["data/feature_store/own_physical_forecasts.parquet"]),
    "physical_neural": (["da_temperature.py", "--stage", "neural"], ["data/feature_store/own_physical_forecasts.parquet"]),
    "realtime": (["scripts/week2/run_extension.py", str(CODE), str(CODE / "reports/regional_sum/rt")], ["data/feature_store/own_physical_forecasts.parquet", "data/processed/north_hub_rt_hourly.parquet"]),
    "regional_load": (["-m","powerforecast.regional_load"], ["data/feature_store/regional_load_profiles.parquet"]),
    "regional_compare": (["regional_experiment.py","--stage","compare"], []),
    "ar_arma": (["-m", "powerforecast.ar_arma"], []),
    "stochastic": (["-c", "from powerforecast.stochastic import run_stochastic; run_stochastic()"], []),
    "physical_components": (["-m", "powerforecast.physical_price", "components"], ["data/processed/renewable_weather_daily", "data/raw/generation_year_archives"]),
    "da2026_tabular": (["da_temperature.py", "--stage", "final_tabular"], ["reports/physical_price/final2026/physical_inputs_before_prices.parquet"]),
    "da2026_neural": (["da_temperature.py", "--stage", "final_neural"], ["reports/physical_price/final2026/physical_inputs_before_prices.parquet"]),
    "current_price_scores": (["-c", "from current_prices import final_scores; final_scores()"], []),
    "price_diagnostics": (["-m", "powerforecast.price_regimes", "diagnose"], ["reports/regional_sum/da/hourly_predictions.csv", "reports/regional_sum/rt/hourly_predictions.csv"]),
    "capacity_collection": (["-m", "powerforecast.capacity_buffer"], []),
    "price_regimes": (["-m", "powerforecast.price_regimes", "fit"], ["data/feature_store/planning_capacity_vintages.parquet"]),
    "price_regime_scores": (["-m", "powerforecast.price_regimes", "compare"], ["reports/market_regimes_extended/predictions.parquet"]),
    "shap_physical_tabular": (["-c", "from powerforecast.shap_physical import run_tabular; run_tabular()"], []),
    "shap_physical_neural": (["-c", "from powerforecast.shap_physical import run_neural; run_neural()"], []),
    "check_official_samples": (["scripts/check_published_forecasts.py"], []),
    "tests": (["-m", "pytest", "-q"], []),
}


def verify_copy():
    records = json.loads((CODE / "retained_manifest.json").read_text())["files"]
    different = [r["path"] for r in records if not (CODE / r["path"]).is_file()
                 or hashlib.sha256((CODE / r["path"]).read_bytes()).hexdigest() != r["sha256"]]
    return {"files":len(records), "differences":different}


def stage_table():
    return [{"stage":name, "missing_inputs":", ".join(p for p in required if not (CODE / p).exists()),
             "command":" ".join(["python"] + args)} for name, (args, required) in STAGES.items()]


def run_stage(name):
    args, required = STAGES[name]
    missing = [p for p in required if not (CODE / p).exists()]
    if missing:
        raise FileNotFoundError(f"{name}: missing inputs: {', '.join(missing)}")
    if (CODE / "data").resolve() != DATA.resolve():
        raise RuntimeError("code/data must point to the project's data folder")
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["MPLBACKEND"] = "Agg"
    env["MPLCONFIGDIR"] = str(CODE / "work/matplotlib")
    env["OMP_NUM_THREADS"] = "2"
    if name in ["physical_prices","physical_neural","realtime","da2026_tabular","da2026_neural","price_diagnostics","price_regimes"]:
        env.update(USE_REGIONAL_HISTORY="1",DA_OUTPUT=str(CODE/"reports/regional_sum/da"),DA_BASELINE=str(CODE/"reports/da_hdd_cdd"))
    log = CODE / "work/logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run([sys.executable] + args, cwd=CODE, env=env,
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{name} failed; see {log}")
    return str(log)
