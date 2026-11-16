"""Test dispatch and reserve ramps on whole pre-RTC+B North Hub spike events."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .paper_rt15 import price_design
from .paper_rt15_exogenous import day_ahead
from .paper_rt15_historical_hubs import event_cohorts, hub_archive, make_panel, threshold_at_budget
from .paper_rt15_reserve_tail import complete_events
from .rt15_experiment import score
from .rt15_system_archive import archive, latest
from .rt15_system_basis import fit, system_quarter
from .rt_dispatch import FIVE, QUARTER, TZ

YEARS = (2023, 2024, 2025)
CALIBRATION = pd.Timestamp("2024-01-01", tz=TZ).tz_convert("UTC")
HOLDOUT = pd.Timestamp("2025-01-01", tz=TZ).tz_convert("UTC")
CUTOVER = pd.Timestamp("2025-12-05", tz=TZ).tz_convert("UTC")
FIELDS = {"RTORPA": "online_adder", "RTORDPA": "deployment_adder", "PRC": "responsive_mw",
          "RTOLCAP": "online_reserve_mw", "RTBP": "dispatch_basepoint_mw"}
MARKET = ["system_lambda", "last_system", "old_basis", "system_change15", "supply_limit_mw"]
RESERVE = ["online_adder", "deployment_adder", "responsive_mw", "online_reserve_mw", "dispatch_headroom",
           "online_adder_change15", "online_reserve_change15"]
RAMPS = ["system_change5", "preceding_change5", "system_change30", "system_acceleration"]


def panel_at_delay(base, reports, component, delay):
    issue = base.index
    now, one, two, prior, old = [latest(issue - i * FIVE, reports, delay).set_axis(issue)
                                 for i in (0, 1, 2, 3, 6)]
    result = base.join(now.drop(columns="run"))
    result["sced_run"] = now.run
    result["last_system"] = now.adjusted
    result["old_basis"] = result.lag_2 - component.reindex(issue-2*QUARTER).to_numpy()
    result["system_change15"] = now.adjusted - prior.adjusted
    result["system_change5"] = now.adjusted - one.adjusted
    result["preceding_change5"] = one.adjusted - two.adjusted
    result["system_acceleration"] = result.system_change5 - result.preceding_change5
    result["system_change30"] = now.adjusted - old.adjusted
    result["dispatch_headroom"] = now.supply_limit_mw - now.dispatch_basepoint_mw
    result["online_adder_change15"] = now.online_adder - prior.online_adder
    result["online_reserve_change15"] = now.online_reserve_mw - prior.online_reserve_mw
    return result


def forecast(train, test, features, root):
    root.mkdir(parents=True, exist_ok=True)
    predictions = {"older_settlement": test.lag_2, "system_with_old_basis": test.last_system + test.old_basis}
    for label, extra in (("market", MARKET), ("reserves", MARKET + RESERVE), ("reserves_and_ramps", MARKET + RESERVE + RAMPS)):
        name = f"direct_{label}"
        predictions[name] = fit(train, test, features+extra, "actual", "lag_2", root / f"{name}.joblib.gz")
    weight = 1 + ((train.actual - train.last_system - train.old_basis).abs()/100).clip(upper=4)
    predictions["large_move_model"] = fit(train, test, features + MARKET + RESERVE + RAMPS,
                                          "actual", "lag_2", root / "large_move_model.joblib.gz",
                                          sample_weight=weight)
    return test.assign(**predictions), list(predictions)


def falling_gate(test):
    return ((test.last_system.ge(150) | test.lag_2.ge(150))
            & (test.system_change5.le(-25) | test.system_change15.le(-50)))


def select_blend(validation):
    direct = validation.direct_reserves_and_ramps
    gate = falling_gate(validation)
    variants = []
    for challenger in ("system_with_old_basis", "large_move_model"):
        gap = (validation[challenger] - direct).where(gate, 0)
        for weight in (0., .25, .5, .75, 1.):
            variants.append({"challenger": challenger, "weight": weight, "n_calibration": len(validation),
                             "n_gate": int(gate.sum()),
                             "mae": (direct + weight*gap - validation.actual).abs().mean()})
    return pd.DataFrame(variants).sort_values(["mae", "weight", "challenger"], ignore_index=True)


def paired_event_audit(root):
    rows = []
    for delay in (1, 5):
        folder = root / f"delay_{delay}min"
        data = pd.read_csv(folder / "event_predictions.csv", parse_dates=["event_start", "quarter"])
        fields = ["last_system", "old_basis", "system_change5", "system_change15", "lag_2"]
        panel = pd.read_parquet(folder / "predictions.parquet", columns=fields)
        diagnostic = data.merge(panel, left_on="quarter", right_index=True, validate="many_to_one")
        diagnostic["quarter_central"] = diagnostic.quarter.dt.tz_convert(TZ)
        reference = (diagnostic.direct_market - diagnostic.actual).abs()
        diagnostic["blend_minus_market_absolute_error"] = (
            (diagnostic.calibrated_falling_blend - diagnostic.actual).abs() - reference)
        diagnostic["direct_ramp_minus_market_absolute_error"] = (
            (diagnostic.direct_reserves_and_ramps - diagnostic.actual).abs() - reference)
        diagnostic.to_csv(folder / "episode_attribution.csv", index=False)
        for phase, group in data.groupby("phase"):
            day = group.event_start.dt.tz_convert(TZ).dt.date
            reference = (group.direct_market - group.actual).abs()
            for model in ("direct_reserves", "direct_reserves_and_ramps", "calibrated_falling_blend"):
                difference = (group[model] - group.actual).abs() - reference
                buckets = difference.groupby(day).agg(["sum", "size"])
                draw = np.random.default_rng(17).integers(0, len(buckets), size=(10000, len(buckets)))
                resampled = (buckets["sum"].to_numpy()[draw].sum(axis=1)
                             / buckets["size"].to_numpy()[draw].sum(axis=1))
                low, high = np.quantile(resampled, [.025, .975])
                rows.append({"delay_minutes": delay, "phase": phase, "model": model, "episodes": len(group),
                             "change_in_absolute_error": difference.mean(), "episodes_improved": int((difference < 0).sum()),
                             "bootstrap_low": low, "bootstrap_high": high})
    pd.DataFrame(rows).to_csv(root / "paired_event_audit.csv", index=False)


def prepare(sources, hub_sources):
    hub = hub_archive(hub_sources, YEARS).loc[lambda frame: frame.index < CUTOVER]
    north = hub.HB_NORTH.rename("price").rename_axis("delivery_start_utc").reset_index()
    design = price_design(north, 2)
    da_paths = [sources / f"DAMLZHBSPP_{year}.zip" for year in YEARS]
    prices = pd.concat([day_ahead(path) for path in da_paths], verify_integrity=True)
    design["day_ahead"] = prices.reindex(design.index.floor("h")).to_numpy()
    design["day_ahead_gap"] = design.day_ahead - design.lag_2
    base, market, geography = make_panel(design, hub)
    files = [sources / f"sced_{year}.zip" for year in YEARS]
    runs = pd.concat([archive(path, extra_fields=FIELDS) for path in files], ignore_index=True)
    runs = runs.loc[runs.run < CUTOVER].sort_values("run")
    if runs.run.duplicated().any() or runs[list(FIELDS.values())].isna().any().any():
        raise ValueError("The historical dispatch archive has invalid reserve values or overlapping runs")
    runs["energy_adder"] = runs.online_adder + runs.deployment_adder
    runs["adjusted"] = runs.system_lambda + runs.energy_adder
    component = system_quarter(hub.index, runs)
    frames = {delay: panel_at_delay(base, runs, component, delay) for delay in (1, 5)}
    paths = files + da_paths + [hub_sources / f"RTMLZHBSPP_{year}.zip" for year in YEARS]
    return hub, frames, market + geography, paths


def run(sources, hub_sources, output):
    output.mkdir(parents=True, exist_ok=True)
    hub, frames, core, paths = prepare(sources, hub_sources)
    required = core + MARKET + RESERVE + RAMPS
    common = frames[1].dropna(subset=required).index.intersection(frames[5].dropna(subset=required).index)
    event = event_cohorts(hub.HB_NORTH)
    heldout = event.loc[event.event_start.ge(HOLDOUT)]
    episodes = complete_events(heldout, common[common >= HOLDOUT])
    metrics, rank = [], []
    for delay, frame in frames.items():
        frame = frame.loc[common]
        development = frame.loc[frame.index + 2 * QUARTER <= CALIBRATION]
        validation = frame.loc[(frame.index >= CALIBRATION) & (frame.index + 2 * QUARTER <= HOLDOUT)]
        training = frame.loc[frame.index + 2 * QUARTER <= HOLDOUT]
        test = frame.loc[frame.index >= HOLDOUT]
        root = output / f"delay_{delay}min"
        fitted, _ = forecast(development, validation, core, root / "development")
        selection = select_blend(fitted)
        selection.to_csv(root / "blend_selection.csv", index=False)
        result, names = forecast(training, test, core, root / "fit")
        weight, challenger = selection.loc[0, ["weight", "challenger"]]
        result["falling_gate"] = falling_gate(result)
        direct = result.direct_reserves_and_ramps
        result["calibrated_falling_blend"] = direct + weight*(result[challenger]-direct).where(result.falling_gate, 0)
        names.append("calibrated_falling_blend")
        phases = episodes.merge(result.reset_index(names="quarter"), on="quarter", validate="many_to_one")
        windows = {"all": result, "above_200": result.loc[result.actual.gt(200)],
                   "falling_gate": result.loc[result.falling_gate], **dict(list(phases.groupby("phase")))}
        for label, group in windows.items():
            if len(group):
                metrics.extend({"delay_minutes": delay, "window": label, "model": name,
                                **score(group.actual.to_numpy(), group[name].to_numpy())} for name in names)
        high = result.actual.gt(200)
        for name in names:
            threshold = threshold_at_budget(result[name], high, 30)
            alarm = result[name].ge(threshold)
            rank.append({"delay_minutes": delay, "model": name, "false_alarms": int((alarm & ~high).sum()),
                         "spike_quarters_detected": int((alarm & high).sum()),
                         "onsets_detected": int(alarm.reindex(phases.loc[phases.phase.eq("onset"), "quarter"]).sum())})
        result[["actual", "lag_2", "sced_run", "falling_gate", *MARKET, *RESERVE, *RAMPS, *names]].to_parquet(
            root / "predictions.parquet")
        phases[["event_start", "phase", "quarter", "event_peak", "actual", "falling_gate", *names]].to_csv(
            root / "event_predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(rank).to_csv(output / "retrospective_matched_alarm_ranks.csv", index=False)
    pd.DataFrame([{"development_n": len(development), "calibration_n": len(validation), "training_n": len(training),
                   "test_n": len(test), "test_last": test.index.max(), "heldout_episodes": episodes.event_start.nunique(),
                   "events_before_coverage_filter": heldout.event_start.nunique()}]).to_csv(
        output / "coverage.csv", index=False)
    rows = []
    for path in paths:
        with path.open("rb") as stream:
            rows.append({"name": path.name, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()})
    pd.DataFrame(rows).to_csv(output / "sources.csv", index=False)
    paired_event_audit(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("sources", "hub-sources", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
