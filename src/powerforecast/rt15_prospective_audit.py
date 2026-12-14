"""Join prospective forecasts and first-seen battery values to published outcomes."""
import argparse
import json
from pathlib import Path

import pandas as pd

from .rt15_battery import attach, snapshot
from .rt_dispatch import QUARTER


def audit(folder, captures, settlement_path, now):
    forecasts = [json.loads(file.read_text()) for file in folder.glob("????????T????Z.json")]
    if not forecasts:
        raise ValueError("No forecast records")
    rows = []
    for f in forecasts:
        issue = pd.Timestamp(f["issue_at_utc"])
        generated = pd.Timestamp(f["generated_at_utc"])
        end = pd.Timestamp(f["delivery_end_utc"])
        if end-issue != QUARTER or issue > generated or generated > now:
            raise ValueError("Invalid forecast timestamps")
        if f["mode"] == "live" and generated-issue > pd.Timedelta(seconds=90):
            raise ValueError("Live forecast missed its deadline")
        for key, value in f["source_metadata"].items():
            if key.endswith(("_published", "_published_at_utc", "_posted_at")) and pd.Timestamp(value) > issue:
                raise ValueError("Price forecast used an input published after issue")
        shadow = f["shadow_forecast"] or {}
        rows.append({"issue_at_utc": issue, "generated_at_utc": generated,
                     "delivery_end_utc": end, "mode": f["mode"],
                     "price_forecast": f["price_usd_mwh"], "model": f["model"],
                     "shadow_price": shadow.get("price_usd_mwh"), "shadow_model": shadow.get("model")})
    frame = pd.DataFrame(rows).sort_values("issue_at_utc")
    frame.issue_at_utc = frame.issue_at_utc.astype("datetime64[ns, UTC]")
    ledger = pd.concat([snapshot(p.parent) for p in captures.glob("**/source.json")], ignore_index=True)
    battery = attach(frame.issue_at_utc, ledger)
    frame = frame.merge(battery, on="issue_at_utc", validate="one_to_one")
    actual = pd.read_csv(settlement_path, parse_dates=["delivery_start_utc", "published_at_utc"]).rename(
        columns={"delivery_start_utc": "issue_at_utc", "price": "actual", "published_at_utc": "actual_posted_at"})
    actual = actual.loc[actual.actual_posted_at.le(now)]
    actual = actual.sort_values("actual_posted_at").drop_duplicates("issue_at_utc")
    if (actual.actual_posted_at < actual.issue_at_utc + QUARTER).any():
        raise ValueError("Observed settlement release precedes interval end")
    result = frame.merge(actual, on="issue_at_utc", how="left", validate="one_to_one")
    result["forecast_status"] = result.actual.notna().map({True: "settled", False: "pending"})
    result["abs_error"] = (result.price_forecast - result.actual).abs()
    result["shadow_abs_error"] = (result.shadow_price - result.actual).abs()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "captures", "settlements"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    table = audit(args.folder, args.captures, args.settlements, pd.Timestamp.now(tz="UTC"))
    table.to_csv(args.folder / "joined_forecasts.csv", index=False)
    print(table[["issue_at_utc", "mode", "battery_net_mw", "price_forecast",
                 "shadow_price", "actual", "forecast_status"]].to_string(index=False))
