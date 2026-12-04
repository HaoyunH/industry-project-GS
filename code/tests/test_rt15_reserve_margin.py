"""Verify the plan is joined as of issue and overlapping resources aren't summed."""
import pandas as pd

from powerforecast.rt15_reserve_margin import align, margin


def test_plan_join_excludes_hourly_revision_until_its_actual_release():
    issue = pd.Timestamp("2026-11-12T03:45Z")
    first = issue - pd.Timedelta(hours=2)
    upcoming = issue + pd.Timedelta(seconds=1)
    data = pd.DataFrame({"issue_at_utc": [issue], "delivery_hour": [issue.floor("h")]})
    vintages = pd.DataFrame({"delivery_hour": [issue.floor("h")] * 2,
                             "plan_posted_at": [first, upcoming],
                             "plan_REGUP": [301, 602]})
    joined = align(data, vintages, "plan")
    assert joined.plan_REGUP.tolist() == [301]


def test_joint_capacity_margin_subtracts_each_distinct_target_once():
    data = pd.DataFrame({
        "issue_at_utc": [pd.Timestamp("2026-11-12T03:45Z")],
        "regup_or_rrs_gw": [10.0], "regup_rrs_or_ecrs_gw": [11.0],
        "upward_combo_gw": [14.0], "regdown_gw": [6.0],
        "plan_REGUP": [200], "plan_RRS": [2800], "plan_ECRS": [1500],
        "plan_NSPIN": [2500], "plan_REGDN": [450], "curve_end_NSPIN": [5300],
        "nspin_curve_below_100_mw": [3700],
    })
    one = margin(data).iloc[0]
    assert one.regup_or_rrs_plan_margin_gw == 7
    assert one.regup_rrs_or_ecrs_plan_margin_gw == 6.5
    assert one.upward_combo_plan_margin_gw == 7
    assert one.regdown_plan_margin_gw == 5.55
    assert one.nspin_curve_extra_gw == 2.8
