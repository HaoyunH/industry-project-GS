"""Evaluate paper-era reserve adders and tail-weighted North Hub forecasts."""
import argparse
import hashlib
from io import BytesIO
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from .paper_rt15_historical_hubs import event_cohorts, threshold_at_budget
from .paper_rt15_system_proxy import BOUNDARY, CALENDAR, MARKET, PHYSICAL, SYSTEM, features
from .rt15_data import normalize
from .rt15_system_archive import archive
from .rt15_system_basis import design, fit, system_quarter
from .rt15_tail_magnitude import assess, forecasts
from .rt_dispatch import QUARTER, TZ

LEGACY = {"RTORPA": "energy_adder", "PRC": "responsive_capability_mw", "RTOLCAP": "online_reserve_mw",
          "RTBP": "dispatch_basepoint_mw"}
RESERVES = [*LEGACY.values(), "dispatch_headroom_mw", "adder_change"]
ANCHORS = ["last_system_price", "older_system_price", "older_north_basis"]
CALIBRATION_START = pd.Timestamp("2014-10-01", tz=TZ).tz_convert("UTC")


def legacy_inputs(panel, reports, components, lag):
    base = features(panel, reports, lag)
    joined = design(panel, reports, components, lag)
    joined["dispatch_headroom_mw"] = joined.supply_limit_mw - joined.dispatch_basepoint_mw
    return base.join(joined[RESERVES + ANCHORS + ["system_lambda_change", "target_system", "target_basis"]])


def complete_events(events, eligible):
    groups = events.groupby("event_start").quarter.agg(["size", "max"])
    expected_quarters = ((groups["max"] - groups.index) // QUARTER + 1).to_numpy()
    observed_quarters = (eligible.searchsorted(groups["max"], side="right")
                         - eligible.searchsorted(groups.index, side="left"))
    complete = groups["size"].eq(3) & (observed_quarters == expected_quarters)
    return events.loc[events.event_start.isin(groups.index[complete])]


def rising_gate(data):
    active = data.last_system_price.ge(150) | data.lag_2.ge(150) | data.system_lambda_change.abs().ge(50)
    return active & data.system_lambda_change.ge(0)


def fit_blend_weight(train, physical_columns, output):
    pre = train.loc[train.index + 2*QUARTER <= CALIBRATION_START]
    valid = train.loc[train.index >= CALIBRATION_START]
    direct = fit(pre, valid, physical_columns, "actual", "lag_2", output / "direct.joblib.gz")
    system = fit(pre, valid, physical_columns, "target_system", "last_system_price", output / "system.joblib.gz")
    basis = fit(pre, valid, physical_columns, "target_basis", "older_north_basis", output / "basis.joblib.gz")
    rising = rising_gate(valid)
    change = (system + basis - direct).where(rising, 0)
    candidates = pd.DataFrame([{"two_part_weight": w, "n_calibration": len(valid),
                                "n_rising_gate": int(rising.sum()),
                                "calibration_mae": ((direct + w*change) - valid.actual).abs().mean(),
                                "fit_last_utc": pre.index.max(), "calibration_first_utc": valid.index.min(),
                                "calibration_last_utc": valid.index.max()}
                               for w in np.linspace(0, 1, 5)]).sort_values(
        ["calibration_mae", "two_part_weight"])
    candidates.to_csv(output / "weights.csv", index=False)
    return candidates.iloc[0].two_part_weight


def official_reserve_adder(path):
    fields = ["DeliveryDate", "DeliveryHour", "DeliveryInterval", "RepeatedHourFlag", "RTRSVPOR"]
    records = []
    with ZipFile(path) as file:
        member, = [name for name in file.namelist() if name.endswith(".xlsx")]
        book = load_workbook(BytesIO(file.read(member)), read_only=True, data_only=True)
        try:
            for sheet in book.worksheets:
                if sheet.title == "Report Info":
                    continue
                sheet.reset_dimensions()
                rows = sheet.values
                for row in islice(rows, 20):
                    header = [str(value).strip() for value in row]
                    if "DeliveryDate" in header:
                        break
                else:
                    raise ValueError(f"No reserve workbook header in {path.name}/{sheet.title}")
                positions = [header.index(field) for field in fields]
                records.extend(tuple(row[i] for i in positions) for row in rows if row and row[0] is not None)
        finally:
            book.close()
    frame = pd.DataFrame(records, columns=fields)
    duplicate = frame.duplicated(subset=fields[:4], keep=False)
    clean = normalize(frame.loc[~duplicate].itertuples(index=False, name=None))
    return (clean.set_index("delivery_start_utc").price.rename("official_reserve_adder"),
            frame.loc[duplicate].assign(source=path.name))


def run(panel_path, paths, output, official_paths):
    output.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(panel_path).sort_index()
    reports = pd.concat([archive(path, extra_fields=LEGACY) for path in paths], ignore_index=True).sort_values("run")
    if reports.run.duplicated().any() or reports[list(LEGACY.values())].isna().any().any():
        raise ValueError("Missing reserve values or duplicate archived runs")
    components = system_quarter(panel.index, reports)
    if official_paths:
        split = [official_reserve_adder(path) for path in official_paths]
        official = pd.concat([series for series, _ in split], verify_integrity=True)
        pd.concat([dupes for _, dupes in split], ignore_index=True).to_csv(
            output / "official_duplicate_quarters.csv", index=False)
        rebuilt = system_quarter(official.index, reports.assign(system_lambda=0))
        audit = official.to_frame().assign(reconstructed_adder=rebuilt)
        audit["reconstruction_error"] = audit.reconstructed_adder - audit.official_reserve_adder
        audit.to_csv(output / "quarter_adder_audit.csv")
    core = [c for c in panel if c.startswith("lag_")] + CALENDAR + MARKET + PHYSICAL
    system = core + SYSTEM + ["supply_limit_mw", "limit_change_mw"]
    physical = system + RESERVES
    component_columns = physical + ANCHORS
    panels = {lag: legacy_inputs(panel, reports, components, lag) for lag in (1, 5)}
    common = panels[1].dropna(subset=component_columns + ["target_system", "target_basis"]).index.intersection(
        panels[5].dropna(subset=component_columns + ["target_system", "target_basis"]).index)
    training = common[common + 2*QUARTER <= BOUNDARY]
    testing = common[common >= BOUNDARY]
    raw_events = event_cohorts(panel.actual)
    heldout = raw_events.loc[raw_events.event_start.ge(BOUNDARY)]
    episodes = complete_events(heldout, testing)
    metrics, deltas, ranks = [], [], []
    for delay, table in panels.items():
        train, test = table.loc[training], table.loc[testing]
        root = output / f"lag{delay}_models"
        root.mkdir(exist_ok=True)
        predictions = {"older_settlement": test.lag_2}
        for label, fields in (("direct_system_only", system), ("direct_plus_reserves", physical),
                              ("direct_plus_reserves_and_basis", component_columns)):
            predictions[label] = fit(train, test, fields, "actual", "lag_2", root / f"{label}.joblib.gz")
        tail, gate = forecasts(train, test, component_columns, root)
        predictions.update(tail)
        calibration = root / "blend_calibration"
        calibration.mkdir(exist_ok=True)
        weight = fit_blend_weight(train, component_columns, calibration)
        direct = predictions["direct_plus_reserves_and_basis"]
        predictions["calibrated_rising_blend"] = direct + weight*(tail["two_part_base"] - direct).where(
            rising_gate(test), 0)
        columns = ["actual", "current_run", "target_system", "target_basis", "lag_2",
                   "system_lambda_change", *RESERVES, *ANCHORS]
        result = test[columns].assign(gate=gate, **predictions)
        scores, comparisons, cases = assess(result, episodes, predictions, delay)
        metrics.extend(scores)
        deltas.extend(comparisons)
        high = result.actual.gt(200)
        for name in ("direct_system_only", "direct_plus_reserves_and_basis", "calibrated_rising_blend",
                     "two_part_base", "move_weighted_when_active", "spike_weighted_when_active"):
            # This uses the test negatives to compare rankings, not to issue live alerts.
            threshold = threshold_at_budget(result[name], high, 15)
            alerted = result[name].ge(threshold)
            ranks.append({"assumed_sced_delay_minutes": delay, "model": name,
                          "threshold": threshold, "false_alarms": int((alerted & ~high).sum()),
                          "spike_quarters_detected": int((alerted & high).sum()),
                          "onsets_detected": int(alerted.reindex(cases.loc[cases.phase.eq("onset"), "quarter"]).sum()),
                          "peaks_detected": int(alerted.reindex(cases.loc[cases.phase.eq("peak"), "quarter"]).sum())})
        result.to_parquet(output / f"lag{delay}_predictions.parquet")
        cases.to_csv(output / f"lag{delay}_event_predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(deltas).to_csv(output / "paired_mae.csv", index=False)
    pd.DataFrame(ranks).to_csv(output / "matched_alarm_ranks.csv", index=False)
    pd.DataFrame([{"train_n": len(training), "test_n": len(testing), "train_start_utc": training.min(),
                   "train_end_utc": training.max(), "test_start_utc": testing.min(), "test_end_utc": testing.max(),
                   "available_events": episodes.event_start.nunique(),
                   "events_before_coverage_filter": heldout.event_start.nunique()}]).to_csv(output / "sample.csv", index=False)
    sources = []
    for path in (panel_path, *paths, *official_paths):
        with path.open("rb") as handle:
            sources.append({"path": str(path), "sha256": hashlib.file_digest(handle, "sha256").hexdigest()})
    pd.DataFrame(sources).to_csv(output / "sources.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--archives", type=Path, nargs="+", required=True)
    parser.add_argument("--official-adders", type=Path, nargs="+", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.panel, args.archives, args.output, args.official_adders)
