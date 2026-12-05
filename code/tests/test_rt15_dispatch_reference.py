import numpy as np
import pandas as pd

from powerforecast.rt15_dispatch_reference import inputs, latest_available


def test_newer_available_run_survives_out_of_order_original_release():
    notes = pd.DataFrame({"run": pd.to_datetime(["2026-11-12T04:05Z", "2026-11-12T04:10Z"], utc=True),
                          "usable_at": pd.to_datetime(["2026-11-12T04:14Z", "2026-11-12T04:11Z"], utc=True)})
    cuts = pd.to_datetime(["2026-11-12T04:12Z", "2026-11-12T04:15Z"], utc=True)
    assert latest_available(cuts, notes).run.tolist() == [notes.run.iloc[1]] * 2


def test_old_component_excludes_quarter_with_an_unreleased_participating_run():
    issue = pd.Timestamp("2026-11-12T04:15Z")
    clock = pd.date_range(issue-pd.Timedelta(hours=1), issue+pd.Timedelta(minutes=15), freq="5min")
    runs = pd.DataFrame({"run": clock, "published": clock+pd.Timedelta(seconds=5),
                         "system_lambda": np.arange(len(clock)) + 30, "energy_adder": 0.,
                         "supply_limit_mw": 60000., "down_limit_mw": 10000.})
    settled = pd.DataFrame({name: 50. for name in ("HB_NORTH", "HB_SOUTH", "HB_HOUSTON", "HB_WEST")},
                           index=pd.DatetimeIndex([issue-pd.Timedelta(minutes=30), issue]))
    settled["settlement_posted"] = settled.index+pd.Timedelta(minutes=20)
    assert len(inputs(pd.DatetimeIndex([issue]), runs, settled, 1)) == 1
    prior_only = settled.loc[settled.index < issue, ["HB_NORTH", "settlement_posted"]]
    assert inputs(pd.DatetimeIndex([issue]), runs, prior_only, 1, use_peers=False).empty
    prospective = inputs(pd.DatetimeIndex([issue]), runs, prior_only, 1, use_peers=False, inference=True)
    assert prospective.lag2.tolist() == [50.]
    assert prospective.actual.isna().all()
    runs.loc[runs.run.eq(issue-pd.Timedelta(minutes=25)), "published"] = issue+pd.Timedelta(seconds=1)
    assert inputs(pd.DatetimeIndex([issue]), runs, settled, 1).empty
    assert inputs(pd.DatetimeIndex([issue]), runs, prior_only, 1, use_peers=False, inference=True).empty
