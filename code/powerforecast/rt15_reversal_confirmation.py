"""Check whether local look-ahead agreement filters out false reversal calls."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .paper_rt15_historical_hubs import event_cohorts
from .rt15_five_minute_curve import summarize
from .rt15_forward_archive import DEVELOPMENT
from .rt15_forward_holdout import COLLECTED, INTERVAL, PUBLISHED, RUN, load, outlook_runs
from .rt_dispatch import FIVE

VARIANTS = ["quarter_components", "gated_drop_curve", "require_low_lookahead", "veto_high_lookahead",
            "veto_unconfirmed_high"]


def outlook_panel(issues, forecasts, clock):
    rows = []
    for issue in issues:
        versions = outlook_runs(forecasts, issue, clock, ["HB_NORTH"])
        info = {"quarter": issue, "outlook": np.nan, "outlook_revision": np.nan,
                "outlook_published": pd.NaT, "outlook_received": pd.NaT,
                "outlook_run": pd.NaT, "outlook_sha256": None}
        if versions:
            run, posted, collected, values, inputs = versions[-1]
            latest = values.HB_NORTH.mean()
            info.update(outlook=latest, outlook_published=posted, outlook_received=collected, outlook_run=run,
                        outlook_sha256="|".join(sorted(inputs.batch_sha256.unique())))
            if len(versions) == 2:
                info["outlook_revision"] = latest - versions[0][3].HB_NORTH.mean()
        rows.append(info)
    return pd.DataFrame(rows).set_index("quarter")


def candidates(frame):
    high = frame.outlook.gt(200)
    low = frame.outlook.le(200)
    # A high but falling local forecast can still confirm a directional drop.
    downward_agreement = frame.outlook.lt(frame.quarter_components) & frame.outlook_revision.lt(0)
    return frame.assign(
        require_low_lookahead=frame.gated_drop_curve.where(low, frame.quarter_components),
        veto_high_lookahead=frame.gated_drop_curve.where(~high, frame.quarter_components),
        veto_unconfirmed_high=frame.gated_drop_curve.where(~high | downward_agreement, frame.quarter_components))


def mirrored_outlook(mirror, supplement):
    sources = [load(mirror)]
    if supplement:
        sources.append(load(supplement))
    rows = pd.concat(sources, ignore_index=True)
    forecasts = rows.loc[rows.kind.eq("outlook")]
    keys = [RUN, INTERVAL, "node"]
    conflicts = forecasts.groupby(keys)[["lmp", PUBLISHED]].nunique().gt(1).any(axis=1)
    if conflicts.any():
        raise ValueError("Archived look-ahead versions disagree")
    return forecasts.sort_values(COLLECTED).drop_duplicates(keys)


def direct_outlook(paths):
    frames = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    frames = frames.sort_values("published").drop_duplicates(["run", "ending"])
    return frames.rename(columns={"run": RUN, "published": PUBLISHED, "sha256": "batch_sha256"}).assign(
        **{INTERVAL: frames.ending-FIVE, COLLECTED: pd.NaT}, node="HB_NORTH")


def run(hubs, replay, november, mirror, supplement, originals, output):
    output.mkdir(parents=True, exist_ok=True)
    prices = pd.read_parquet(hubs).HB_NORTH
    events = event_cohorts(prices)
    mirrored = mirrored_outlook(mirror, supplement)
    direct = direct_outlook(originals)
    scores, differences = [], []
    for delay in (1, 5):
        folder = output / f"delay_{delay}min"
        folder.mkdir(exist_ok=True)
        for clock in (PUBLISHED, COLLECTED, f"{PUBLISHED}_matched_clocks", "november_direct"):
            if clock == "november_direct":
                path = november / folder.name / "original_release_predictions.parquet"
                source, time = direct, PUBLISHED
                scope = events.loc[events.event_start.eq(DEVELOPMENT)]
            else:
                path = replay / folder.name / f"{clock}_predictions.parquet"
                source, time = mirrored, COLLECTED if clock == COLLECTED else PUBLISHED
                scope = events.loc[events.event_start.lt(DEVELOPMENT)]
            if not path.exists():
                continue
            baseline = pd.read_parquet(path)
            block = candidates(baseline.join(outlook_panel(baseline.index, source, time)))
            if not block.outlook_published.dropna().le(block.outlook_published.dropna().index).all():
                raise ValueError("Future RTD posting joined to forecasts")
            if time == COLLECTED and not block.outlook_received.dropna().le(block.outlook_received.dropna().index).all():
                raise ValueError("Future RTD receipt joined to forecasts")
            scores.extend(dict(row, delay_minutes=delay)
                          for row in summarize(block, scope, VARIANTS, folder, clock))
            changed = block[VARIANTS[2:]].ne(block.gated_drop_curve, axis=0).any(axis=1)
            differences.append(block.loc[changed, ["actual", "outlook", "outlook_revision", "outlook_published",
                                                    "outlook_received", *VARIANTS]].assign(
                                                        delay_minutes=delay, sample=clock))
    pd.DataFrame(scores).to_csv(output / "metrics.csv", index=False)
    pd.concat(differences).rename_axis("quarter").to_csv(output / "changed_forecasts.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hubs", "replay", "november", "mirror", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--supplement", type=Path)
    parser.add_argument("--originals", type=Path, nargs="+", required=True)
    run(**vars(parser.parse_args()))
