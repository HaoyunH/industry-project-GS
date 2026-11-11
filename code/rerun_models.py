"""Run the unchanged local experiments against the shipped data."""
from pathlib import Path
from datetime import datetime, timezone
import importlib.metadata
import json
import os
import subprocess
import sys
import time
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "work/replication"
OUT.mkdir(parents=True, exist_ok=True)


def prepare_inputs():
    gas = pd.read_parquet(ROOT / "data/feature_store/henry_hub_weekly_asof.parquet")
    assert gas.week_start.is_unique
    assert (pd.to_datetime(gas.observation_date) <= pd.to_datetime(gas.vintage_date)).all()
    folder = ROOT / "reports/gas_vintages"
    folder.mkdir(exist_ok=True)
    (folder / "collection.json").write_text(json.dumps({"status":"completed", "rows":len(gas),
        "origin":"Existing shipped Henry Hub ledger; local readiness metadata only, no new download or publication certification."}, indent=2))
    (OUT / "prepared_inputs.json").write_text(json.dumps({
        "gas_collection":"Readiness marker reconstructed from the shipped ledger; original timing limitations unchanged."}, indent=2))


def main():
    from local_workflow import STAGES
    prepare_inputs()
    jobs = [(name, *STAGES[name]) for name in [
        "regional_load", "physical_prices", "physical_neural", "realtime", "ar_arma", "stochastic",
        "physical_components"]]
    jobs += [
        ("da2026_tabular", *STAGES["da2026_tabular"]),
        ("da2026_neural", *STAGES["da2026_neural"]),
    ]
    versions = {p:importlib.metadata.version(p) for p in ["numpy","pandas","scikit-learn","statsmodels","lightgbm","torch","shap"]}
    state_path = OUT / "run_status.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"stages":[], "started":datetime.now(timezone.utc).isoformat()}
    state["runtime"] = versions
    state["python"] = sys.version
    state["status"] = "running"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg",
               MPLCONFIGDIR=str(ROOT / "work/matplotlib"), OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    for name, args, required in jobs:
        previous = next((r for r in state["stages"] if r["stage"] == name), None)
        regional=name in ["regional_load","physical_prices","physical_neural","realtime","da2026_tabular","da2026_neural"]
        if previous and previous["status"] in ["completed", "skipped_missing_data"] and (not regional or previous.get("feature_revision")=="regional_sum_v2"):
            continue
        if previous:
            state["stages"].remove(previous)
        missing = [p for p in required if not (ROOT / p).exists()]
        record = {"stage":name, "status":"running", "command":args}
        if regional:record["feature_revision"]="regional_sum_v2"
        state["stages"].append(record)
        if missing:
            record.update(status="skipped_missing_data", missing=missing)
            state_path.write_text(json.dumps(state, indent=2))
            print(name, "SKIPPED", missing, flush=True)
            continue
        log = OUT / f"{name}.log"
        record["log"] = str(log)
        state_path.write_text(json.dumps(state, indent=2))
        print(name, "START", flush=True)
        start = time.monotonic()
        with log.open("w", encoding="utf-8") as stream:
            active_env=env | ({"USE_REGIONAL_HISTORY":"1","DA_OUTPUT":str(ROOT/"reports/regional_sum/da"),"DA_BASELINE":str(ROOT/"reports/da_hdd_cdd")} if regional else {})
            result = subprocess.run([sys.executable] + args, cwd=ROOT, env=active_env, stdout=stream, stderr=subprocess.STDOUT)
        record.update(status="completed" if result.returncode == 0 else "failed",
                      exit_code=result.returncode, seconds=round(time.monotonic()-start, 2))
        if result.returncode:
            record["error_tail"] = log.read_text(encoding="utf-8", errors="replace")[-2200:]
        state_path.write_text(json.dumps(state, indent=2))
        print(name, record["status"], record["seconds"], flush=True)
    state["status"] = "finished"
    state["finished"] = datetime.now(timezone.utc).isoformat()
    state_path.write_text(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()
