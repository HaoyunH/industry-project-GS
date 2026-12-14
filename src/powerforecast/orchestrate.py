"""Source-only research orchestration. Inputs and outputs stay local and ignored.

No command downloads data or sends orders. A new fit gets an isolated output
directory. Validation selects rules; backtesting never reselects them on test.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
MODELS = ["ols", "ridge", "elastic_net", "random_forest", "lightgbm", "xgboost", "median_weekday4"]
STAGES = ["fit", "validate", "backtest", "report"]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    def clean(item):
        if isinstance(item, dict): return {key: clean(val) for key, val in item.items()}
        if isinstance(item, (list, tuple)): return [clean(val) for val in item]
        if isinstance(item, float) and not math.isfinite(item): return str(item)
        return item
    Path(path).write_text(json.dumps(clean(value), indent=2, allow_nan=False) + "\n")


def config(workflow, root=ROOT):
    path = Path(root) / "configs/workflows" / f"{workflow}.json"
    if not path.exists():
        raise ValueError(f"Workflow configuration missing: {path}")
    return json.loads(path.read_text())


def plan(workflow="selected_trading", root=ROOT):
    value = config(workflow, root)
    return {"workflow": workflow, "models": MODELS if workflow == "selected_trading" else value.get("models", []),
        "stages": value.get("stages", STAGES), "configuration": value,
        "output": "output/orchestrated/<new_run_id>",
        "policy": "Local research only. New validation policy is not asserted to reproduce an older selected strategy."}


def _paths(value, root):
    inputs = value.get("inputs", {})
    return {name: Path(root) / path for name, path in inputs.items()}


def load(value, root=ROOT):
    import numpy as np
    import pandas as pd

    paths = _paths(value, root)
    frame = pd.read_parquet(paths["price_panel"])
    design = pd.read_parquet(paths["features"])
    if len(frame) != len(design) or not frame.index.equals(design.index):
        raise ValueError("Price and feature row alignment differs")
    experiment = json.loads((Path(root) / value["experiment_config"]).read_text())
    columns = experiment.get("feature_columns", experiment.get("features"))
    if not columns or not set(columns).issubset(design.columns):
        raise ValueError("Resolved feature list missing or absent from input matrix")
    if set(columns) & {"rt_price_usd_mwh", "da_actual", "spread_target", "predicted_rt", "predicted_spread"}:
        raise ValueError("Target or fitted predictions included as input features")
    frame = frame.copy()
    frame["delivery_date"] = pd.to_datetime(frame.delivery_date).dt.normalize()
    frame["issue_at_utc"] = pd.to_datetime(frame.issue_at_utc, utc=True)
    frame["delivery_start_utc"] = pd.to_datetime(frame.delivery_start_utc, utc=True)
    if frame.delivery_start_utc.duplicated().any() or not frame.delivery_start_utc.gt(frame.issue_at_utc).all():
        raise ValueError("Duplicate delivery intervals or inputs issued after delivery")
    if not np.isfinite(frame[["rt_price_usd_mwh", "da_actual"]]).all().all():
        raise ValueError("Missing/nonfinite outcome labels")
    masks = {}
    for role in ["train", "validation", "test"]:
        span = value["splits"][role]
        masks[role] = frame.delivery_date.between(span["start"], span["end"])
        if not masks[role].any():
            raise ValueError(f"Empty {role} split")
    ready = (frame.delivery_date + pd.Timedelta(days=1, hours=9)).dt.tz_localize("America/Chicago").dt.tz_convert("UTC")
    for earlier, later in [("train", "validation"), ("validation", "test")]:
        if (masks[earlier] & masks[later]).any():
            raise ValueError("Overlapping split dates")
        if ready[masks[earlier]].max() > frame.loc[masks[later], "issue_at_utc"].min():
            raise ValueError(f"{earlier} labels unavailable at first {later} decision")
    return frame, design[columns], masks, experiment


def check(workflow="selected_trading", root=ROOT):
    value = config(workflow, root)
    if value.get("kind") == "legacy":
        requires = sorted({name for stage in value.get("stages", []) for name in stage.get("requires", [])})
        missing = [name for name in requires if not (Path(root)/name).exists()]
        return {"status": "blocked" if missing else "ready", "missing_local_inputs": missing,
            "scope": "Legacy stage prerequisites only; later stages may require earlier stage outputs",
            "warning": "Explicit legacy execution uses its original local output/cache paths"}
    missing = [str(path.relative_to(root)) for path in _paths(value, root).values() if not path.is_file()]
    if missing:
        return {"status": "blocked", "missing_local_inputs": missing,
                "message": "Supply locally generated inputs; nothing is downloaded or fitted."}
    if workflow != "selected_trading":
        return {"status": "ready", "scope": "Recipe input existence only", "workflow": workflow}
    frame, design, masks, experiment = load(value, root)
    return {"status": "ready", "feature_columns": len(design.columns),
        "splits": {name: {"rows": int(mask.sum()), "days": int(frame.loc[mask, "delivery_date"].nunique()),
                           "first": str(frame.loc[mask, "delivery_date"].min().date()),
                           "last": str(frame.loc[mask, "delivery_date"].max().date())} for name, mask in masks.items()},
        "scope": "Row/label-readiness checks; original feature publication tapes remain uncertified"}


def estimator(model, experiment):
    from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
    from sklearn.ensemble import RandomForestRegressor

    if model == "ols": return LinearRegression()
    if model == "ridge": return Ridge(alpha=100.)
    if model == "elastic_net": return ElasticNet(alpha=.25, l1_ratio=.5, max_iter=10000)
    if model == "random_forest": return RandomForestRegressor(n_estimators=64, max_depth=8,
        min_samples_leaf=40, max_features=.5, max_samples=.7, random_state=17, n_jobs=1)
    if model == "lightgbm":
        from lightgbm import LGBMRegressor
        params = experiment.get("lightgbm_parameters", experiment.get("parameters", {}))
        return LGBMRegressor(**params)
    if model == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=200, max_depth=3, min_child_weight=50,
            learning_rate=.035, reg_lambda=20, random_state=17, n_jobs=1)
    raise ValueError(f"Unsupported fitted estimator: {model}")


def fit(folder, value, model, root=ROOT):
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    frame, design, masks, experiment = load(value, root)
    predictions = frame.loc[masks["validation"] | masks["test"],
        ["delivery_date", "delivery_start_utc", "issue_at_utc", "hour_ending", "da_actual", "rt_price_usd_mwh"]].copy()
    predictions["split"] = np.where(masks["test"].loc[predictions.index], "test", "validation")
    parameters = {}
    for target in ["rt", "spread"]:
        if model == "median_weekday4":
            # Collapse fall-back duplicates before shifting, so today's first
            # 01:00 occurrence cannot forecast today's second occurrence.
            ordered = frame.groupby(["delivery_date", "hour_ending"], as_index=False).agg(
                rt_price_usd_mwh=("rt_price_usd_mwh", "mean"), da_actual=("da_actual", "mean"))
            medians = {}
            for name, label in [("rt", "rt_price_usd_mwh"), ("da", "da_actual")]:
                values = ordered.groupby([ordered.delivery_date.dt.dayofweek, ordered.hour_ending])[label].transform(
                    lambda s: s.shift(1).rolling(4, min_periods=1).median())
                lookup = ordered[["delivery_date", "hour_ending"]].assign(value=values)
                medians[name] = frame[["delivery_date", "hour_ending"]].merge(lookup,
                    on=["delivery_date", "hour_ending"], how="left", validate="many_to_one").value.set_axis(frame.index)
            output = medians["rt"] if target == "rt" else medians["rt"]-medians["da"]
            predictions["predicted_"+target] = output.loc[predictions.index]
            parameters[target] = {"window": "previous four same weekdays and local hours", "fitted_weights": False}
        else:
            labels = frame.rt_price_usd_mwh if target == "rt" else frame.rt_price_usd_mwh-frame.da_actual
            model_fit = make_pipeline(SimpleImputer(add_indicator=True), StandardScaler(), estimator(model, experiment))
            model_fit.fit(design.loc[masks["train"]], labels.loc[masks["train"]])
            predictions["predicted_"+target] = model_fit.predict(design.loc[predictions.index])
            parameters[target] = model_fit.steps[-1][1].get_params()
            joblib.dump({"model": model_fit, "features": list(design.columns)}, folder/f"{model}_{target}.joblib")
    if not np.isfinite(predictions[["predicted_rt", "predicted_spread"]]).all().all():
        raise ValueError("Nonfinite predictions; provide sufficient baseline warmup history")
    predictions.to_parquet(folder/"predictions.parquet", index=False)
    try: revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL).decode().strip()
    except (OSError, subprocess.CalledProcessError): revision = "unavailable"
    versions = {}
    for name in ["numpy", "pandas", "scikit-learn", "lightgbm", "xgboost", "joblib"]:
        try: versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: pass
    write(folder/"manifest.json", {"workflow": "selected_trading", "model": model,
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "git_revision": revision,
        "source_sha256": sha(Path(__file__)), "configuration": value, "estimator_parameters": parameters,
        "feature_columns": list(design.columns), "input_sha256": {name: sha(path) for name, path in _paths(value, root).items()},
        "experiment_config_sha256": sha(Path(root)/value["experiment_config"]), "dependency_versions": versions,
        "splits": check("selected_trading", root)["splits"],
        "policy": "New no-percentage-cap validation; not a claim of parity with historical selected thresholds"})


def orders(predictions, policy, rules):
    import numpy as np

    f = predictions.loc[predictions.hour_ending.between(7, 22)].copy()
    if f.empty or not f.groupby("delivery_date").size().eq(16).all():
        raise ValueError("Require all16 peak hours for every scored day")
    if not f.groupby("delivery_date").hour_ending.nunique().eq(16).all():
        raise ValueError("Duplicate peak hours")
    mean = f.groupby("delivery_date").predicted_spread.transform("mean")
    cost = float(policy.get("cost_usd_mwh", 1.))
    f["order_mw"] = 0.
    f["limit_usd_mwh"] = 0.
    f["filled_mw"] = 0.
    for side in ["buy", "sell"]:
        rule = rules[side]
        if not rule["enabled"]: continue
        threshold = float(rule["threshold"])
        active = mean > threshold+cost if side == "buy" else mean < -threshold-cost
        limit = (f.predicted_rt-threshold-cost).clip(policy.get("buy_min", -250.), policy.get("buy_max", 50.)) if side == "buy" else (f.predicted_rt+threshold+cost).clip(lower=policy.get("sell_min", -50.))
        direction = float(policy.get("max_mw", 1.)) * (1. if side == "buy" else -1.)
        if abs(direction) > 1 or direction == 0: raise ValueError("This workflow supports positions above0 and at most1MW")
        filled = active & (f.da_actual < limit if side == "buy" else f.da_actual > limit)
        f.loc[active, "order_mw"] = direction
        f.loc[active, "limit_usd_mwh"] = limit.loc[active]
        f.loc[filled, "filled_mw"] = direction
    f["gross_pnl"] = f.filled_mw*(f.rt_price_usd_mwh-f.da_actual)
    f["cost"] = f.filled_mw.abs()*cost
    f["net_pnl"] = f.gross_pnl-f.cost
    return f


def validate(folder, value):
    import pandas as pd
    p = pd.read_parquet(folder/"predictions.parquet")
    valid = p.loc[p.split.eq("validation")]
    policy = value["policy"]
    candidates, selected = [], {}
    for side in ["buy", "sell"]:
        for threshold in policy.get("thresholds", [0., 5., 20., 40.]):
            rules = {s: {"enabled": s == side, "threshold": float(threshold)} for s in ["buy", "sell"]}
            score = float(orders(valid, policy, rules).net_pnl.sum())
            candidates.append({"side": side, "threshold": float(threshold), "validation_pnl": score})
        best = max([r for r in candidates if r["side"] == side], key=lambda r: (r["validation_pnl"], r["threshold"]))
        selected[side] = {**best, "enabled": best["validation_pnl"] > 0}
    pd.DataFrame(candidates).to_csv(folder/"validation_candidates.csv", index=False)
    write(folder/"rules.json", selected)


def backtest(folder, value):
    import numpy as np
    import pandas as pd
    predictions = pd.read_parquet(folder/"predictions.parquet")
    test = predictions.loc[predictions.split.eq("test")]
    rules = json.loads((folder/"rules.json").read_text())
    f = orders(test, value["policy"], rules)
    f.to_parquet(folder/"orders.parquet", index=False)
    d = f.groupby("delivery_date").agg(net_pnl=("net_pnl", "sum"), gross_pnl=("gross_pnl", "sum"),
        filled_mwh=("filled_mw", lambda s: s.abs().sum()))
    d.to_csv(folder/"daily_pnl.csv")
    rows = []
    for year, g in [(0, d), *list(d.groupby(d.index.year))]:
        pnl = g.net_pnl.to_numpy(); equity = np.r_[0., pnl.cumsum()]; sd = pnl.std(ddof=1)
        rows.append({"year": int(year), "days": len(g), "net_pnl": float(pnl.sum()),
            "filled_mwh": float(g.filled_mwh.sum()), "worst_day": float(pnl.min()),
            "max_drawdown": float((np.maximum.accumulate(equity)-equity).max()),
            "daily_pnl_sharpe_sqrt365": float(np.sqrt(365)*pnl.mean()/sd) if sd > 0 else None})
    pd.DataFrame(rows).to_csv(folder/"metrics.csv", index=False)
    errors = []
    for label in ["rt", "spread"]:
        actual = test.rt_price_usd_mwh if label == "rt" else test.rt_price_usd_mwh-test.da_actual
        error = test["predicted_"+label]-actual
        errors.append({"target": label, "mae": float(error.abs().mean()), "rmse": float(np.sqrt((error**2).mean()))})
    pd.DataFrame(errors).to_csv(folder/"forecast_metrics.csv", index=False)


def report(folder):
    manifest = json.loads((folder/"manifest.json").read_text())
    text = "# Local research run\n\n"
    text += f"Model: `{manifest['model']}`. Run: `{folder.name}`.\n\n"
    text += "Validation-only side/buffer selection; fixed1MW maximum; no percentage caps. Historical publication assumptions are not certified by this replay. No live orders or CAGR are produced.\n\n"
    text += "Inputs, dependency versions, exact splits and feature columns: `manifest.json`.\n\n"
    for name in ["metrics.csv", "forecast_metrics.csv", "validation_candidates.csv"]:
        text += f"## {name}\n\n```csv\n{(folder/name).read_text()}```\n\n"
    (folder/"REPORT.md").write_text(text)


def run(workflow, model="lightgbm", stage="all", run_id=None, root=ROOT):
    value = config(workflow, root)
    if workflow != "selected_trading":
        if stage == "all":
            raise ValueError("Legacy workflows require an explicit --stage; inspect plan first")
        recipe = next((s for s in value.get("stages", []) if s["id"] == stage), None)
        if not recipe or not isinstance(recipe.get("command"), list):
            raise ValueError("Workflow has no requested executable stage; inspect plan")
        missing = [name for name in recipe.get("requires", []) if not (Path(root)/name).exists()]
        if missing: raise ValueError("Missing local stage inputs: " + ", ".join(missing))
        run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+"_"+workflow
        if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id): raise ValueError("Invalid run ID")
        folder = Path(root)/"output/orchestrated"/run_id
        folder.mkdir(parents=True, exist_ok=False)
        command = [sys.executable, *recipe["command"]]
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(Path(root)/"src"), str(Path(root)/"code")])
        write(folder/"manifest.json", {"workflow": workflow, "stage": stage, "command": command,
            "output_policy": "Legacy stage retains original output/cache locations, which may be reused or overwritten",
            "requires": recipe.get("requires", []), "produces": recipe.get("produces", [])})
        with (folder/"command.log").open("w") as log:
            subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        return folder
    if model not in MODELS: raise ValueError("Unknown model")
    if stage not in ["all"] + STAGES: raise ValueError("Unknown selected_trading stage")
    if run_id is None:
        if stage not in ["all", "fit"]: raise ValueError("Later stages require --run-id")
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+"_"+model
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id): raise ValueError("Invalid run ID")
    folder = Path(root)/"output/orchestrated"/run_id
    if stage in ["fit", "all"]:
        if folder.exists(): raise ValueError("Run already exists; fit requires a new run ID")
        readiness = check(workflow, root)
        if readiness["status"] != "ready": raise ValueError(json.dumps(readiness))
        folder.mkdir(parents=True)
        fit(folder, value, model, root)
    else:
        manifest = json.loads((folder/"manifest.json").read_text())
        if manifest["model"] != model: raise ValueError("Model differs from fitted run")
        if manifest["configuration"] != value: raise ValueError("Workflow changed since fit; create a new run")
    stages = STAGES[1:] if stage == "all" else [stage] if stage != "fit" else []
    for selected in stages:
        if selected == "validate": validate(folder, value)
        elif selected == "backtest": backtest(folder, value)
        elif selected == "report": report(folder)
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    for name in ["plan", "check", "run"]:
        p = commands.add_parser(name); p.add_argument("--workflow", default="selected_trading")
        if name == "run":
            p.add_argument("--model", choices=MODELS, default="lightgbm")
            p.add_argument("--stage", default="all")
            p.add_argument("--run-id")
    args = parser.parse_args(argv)
    if args.command == "list":
        answer = {"workflows": [p.stem for p in sorted((ROOT/"configs/workflows").glob("*.json"))]}
    elif args.command == "plan": answer = plan(args.workflow)
    elif args.command == "check": answer = check(args.workflow)
    else:
        result = run(args.workflow, args.model, args.stage, args.run_id)
        answer = {"status": "completed", "local_output": str(result) if result else "legacy recipe output"}
    print(json.dumps(answer, indent=2))
    if args.command == "check" and answer["status"] != "ready": raise SystemExit(1)


if __name__ == "__main__":
    main()
