"""Check holdout episode definition and validation-only alert cutoff."""
import numpy as np
import pandas as pd

from powerforecast.paper_rt15_historical_hubs import event_cohorts, threshold_at_budget


def test_spike_groups_and_phase_times_do_not_mix_separate_events():
    dates = pd.date_range("2015-01-03T00:00Z", periods=10, freq="15min")
    prices = pd.Series([31., 240., 220., 42., 47., 35., 23., 300., 160., 30.], index=dates)
    phases = event_cohorts(prices)
    assert phases.event_start.nunique() == 2
    assert phases.loc[phases.phase.eq("onset"), "quarter"].tolist() == [dates[1], dates[7]]
    assert phases.loc[phases.phase.eq("first_sub_200"), "quarter"].tolist() == [dates[3], dates[8]]


def test_alert_budget_handles_ties_without_exceeding_false_alerts():
    values = np.array([9., 9., 3., 5., 8.])
    spike = np.array([False, False, False, False, True])
    cutoff = threshold_at_budget(values, spike, budget=1)
    assert np.sum((values >= cutoff) & ~spike) <= 1
