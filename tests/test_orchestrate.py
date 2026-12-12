import json

import numpy as np
import pandas as pd
import pytest

from powerforecast.orchestrate import check, orders, run, validate


def fixture_project(root):
    (root/"configs/workflows").mkdir(parents=True)
    (root/"configs/experiments").mkdir()
    (root/"data").mkdir()
    days = pd.to_datetime(["2022-01-01", "2022-01-02", "2025-01-01", "2025-01-02", "2026-01-01", "2026-01-02"])
    rows = []
    for day in days:
        for he in range(7, 23):
            rows.append(dict(delivery_date=day, hour_ending=he,
                issue_at_utc=(day-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_localize("America/Chicago").tz_convert("UTC"),
                delivery_start_utc=(day+pd.Timedelta(hours=he-1)).tz_localize("America/Chicago").tz_convert("UTC"),
                da_actual=40.+he, rt_price_usd_mwh=20.+he))
    frame = pd.DataFrame(rows)
    frame.to_parquet(root/"data/prices.parquet", index=False)
    pd.DataFrame({"hour": frame.hour_ending.astype(float)}).to_parquet(root/"data/features.parquet", index=False)
    (root/"configs/experiments/experiment.json").write_text(json.dumps({"features": ["hour"]}))
    config = dict(inputs=dict(price_panel="data/prices.parquet", features="data/features.parquet"),
        experiment_config="configs/experiments/experiment.json",
        splits={name: dict(start=start, end=end) for name,start,end in [
            ("train", "2022-01-01", "2022-01-02"), ("validation", "2025-01-01", "2025-01-02"),
            ("test", "2026-01-01", "2026-01-02")]},
        policy=dict(thresholds=[0,5,20,40], cost_usd_mwh=1, max_mw=1))
    (root/"configs/workflows/selected_trading.json").write_text(json.dumps(config))
    return config


def test_complete_run_uses_isolated_outputs_and_refuses_overwrite(tmp_path):
    fixture_project(tmp_path)
    folder = run("selected_trading", "ols", run_id="synthetic", root=tmp_path)
    assert (folder/"REPORT.md").is_file()
    assert (folder/"manifest.json").is_file()
    metrics = pd.read_csv(folder/"metrics.csv")
    assert metrics.iloc[0].net_pnl == pytest.approx(16*2*19)
    with pytest.raises(ValueError, match="already exists"):
        run("selected_trading", "ols", run_id="synthetic", root=tmp_path)


def test_test_labels_do_not_change_validation_rule(tmp_path):
    value = fixture_project(tmp_path)
    folder = run("selected_trading", "ols", stage="fit", run_id="one", root=tmp_path)
    validate(folder, value)
    before = (folder/"rules.json").read_bytes()
    p = pd.read_parquet(folder/"predictions.parquet")
    p.loc[p.split.eq("test"), ["da_actual", "rt_price_usd_mwh"]] = [9000., -250.]
    p.to_parquet(folder/"predictions.parquet", index=False)
    validate(folder, value)
    assert before == (folder/"rules.json").read_bytes()


def test_readiness_blocks_unavailable_validation_labels(tmp_path):
    fixture_project(tmp_path)
    p = tmp_path/"configs/workflows/selected_trading.json"
    value = json.loads(p.read_text())
    value["splits"]["validation"]["end"] = "2026-01-01"
    p.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="Overlapping|unavailable"):
        check(root=tmp_path)


def test_missing_data_check_never_creates_output(tmp_path):
    fixture_project(tmp_path)
    (tmp_path/"data/features.parquet").unlink()
    assert check(root=tmp_path)["status"] == "blocked"
    assert not (tmp_path/"output").exists()


def test_strict_limit_and_cost_cashflows():
    day = pd.Timestamp("2026-01-01")
    f = pd.DataFrame(dict(delivery_date=[day]*16, hour_ending=range(7,23),
        predicted_spread=[-10.]*16, predicted_rt=[20.]*16, da_actual=[21.]*16, rt_price_usd_mwh=[15.]*16))
    rules = dict(buy=dict(enabled=False, threshold=0), sell=dict(enabled=True, threshold=0))
    assert orders(f, {}, rules).filled_mw.abs().sum() == 0
    f["da_actual"] = 22.
    z = orders(f, {}, rules)
    assert z.net_pnl.sum() == pytest.approx(16*6.)


def test_legacy_requires_explicit_stage_and_logs_command(tmp_path):
    (tmp_path/"configs/workflows").mkdir(parents=True)
    value = {"kind": "legacy", "stages": [{"id": "inspect", "requires": [],
        "produces": [], "command": ["-c", "print('local recipe completed')"]}]}
    (tmp_path/"configs/workflows/legacy.json").write_text(json.dumps(value))
    with pytest.raises(ValueError, match="explicit --stage"):
        run("legacy", root=tmp_path)
    folder = run("legacy", stage="inspect", run_id="legacy_test", root=tmp_path)
    assert "local recipe completed" in (folder/"command.log").read_text()
    assert "original output/cache" in (folder/"manifest.json").read_text()


def test_modified_workflow_cannot_continue_fitted_run(tmp_path):
    value = fixture_project(tmp_path)
    run("selected_trading", "ols", stage="fit", run_id="frozen", root=tmp_path)
    value["policy"]["cost_usd_mwh"] = 5
    (tmp_path/"configs/workflows/selected_trading.json").write_text(json.dumps(value))
    with pytest.raises(ValueError, match="Workflow changed"):
        run("selected_trading", "ols", stage="validate", run_id="frozen", root=tmp_path)
