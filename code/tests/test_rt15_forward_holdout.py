import pandas as pd

from powerforecast.rt15_forward_holdout import COLLECTED, INTERVAL, PUBLISHED, RUN, outlook_runs


def test_outlook_uses_complete_target_starts_and_the_chosen_availability_clock():
    issue = pd.Timestamp("2026-11-12T04:15Z")
    targets = pd.date_range(issue, periods=3, freq="5min")
    minutes = pd.Timedelta(minutes=1)
    rows = []
    for offset, delay, starts in [(10, 2, targets), (5, 8, targets), (4, 2, targets[:2]), (1, 2, targets)]:
        run = issue-offset*minutes
        rows.extend({RUN: run, PUBLISHED: run+minutes, COLLECTED: run+delay*minutes,
                     INTERVAL: target, "node": "HB_NORTH", "lmp": offset} for target in starts)
    # A run posted exactly at issue is usable on the publication clock.
    frame = pd.DataFrame(rows)
    official = outlook_runs(frame, issue, PUBLISHED, ["HB_NORTH"])
    received = outlook_runs(frame, issue, COLLECTED, ["HB_NORTH"])

    assert [snapshot[0] for snapshot in official] == [issue-5*minutes, issue-minutes]
    assert [snapshot[0] for snapshot in received] == [issue-10*minutes]
    assert received[0][3].index.equals(targets.rename(INTERVAL))
