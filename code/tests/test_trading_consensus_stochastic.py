import numpy as np
import pandas as pd
import pytest

from powerforecast.trading_consensus_stochastic import apply_consensus, market_library, error_schedules


def test_consensus_changes_quantity_only_and_preserves_original_clock_and_gate():
    days = pd.date_range('2025-02-01', periods=3)
    s = pd.DataFrame({'delivery_date': days, 'requested_mw': [2., 0., 1.],
                      'state_available_at_utc': ['2025-01-30T15:00:00Z']*3})
    changed = apply_consensus(s, pd.Series([.5, 1., 0.], index=days))
    np.testing.assert_array_equal(changed.requested_mw, [1., 0., 0.])
    np.testing.assert_array_equal(s.requested_mw, [2., 0., 1.])
    assert changed.state_available_at_utc.equals(s.state_available_at_utc)
    with pytest.raises(ValueError):
        apply_consensus(s, pd.Series([1.], index=days[:1]))


def test_monthly_fit_rejects_future_training_labels_before_simulation():
    fit = {'training_labels_latest_available_at_utc': '2025-02-01T16:00:00Z'}
    with pytest.raises(ValueError, match='future labels'):
        market_library(pd.DataFrame(), [pd.Timestamp('2025-02-02')], {'2025-02': fit})


def test_forecast_error_fit_cannot_be_applied_before_it_was_known():
    orders = pd.DataFrame({'delivery_date': pd.to_datetime(['2024-12-31', '2025-01-01']),
        'issue_at_utc': pd.to_datetime(['2024-12-30T15:00Z', '2024-12-31T15:00Z']),
        'predicted_spread': [-2., -3.], 'da_actual': [30., 30.], 'rt_price_usd_mwh': [25., 26.]})
    fit = {'training_labels_latest_available_at_utc': '2025-01-01T15:00:00Z'}
    with pytest.raises(ValueError, match='future labels'):
        error_schedules(orders, fit)
