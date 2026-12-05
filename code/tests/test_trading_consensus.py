import numpy as np
import pandas as pd
import pytest

from powerforecast import trading_consensus as consensus


def test_votes_exclude_own_forecast_and_treat_zero_as_non_sell():
    p = pd.DataFrame({'random_forest': [-100., 100., 100.],
                      'xgboost': [-2., -2., 0.], 'recent_median': [-1., 0., 4.]})
    np.testing.assert_array_equal(consensus.disagreement_multiplier(p, 'random_forest'), [1., .5, 0.])
    p['random_forest'] *= -1
    np.testing.assert_array_equal(consensus.disagreement_multiplier(p, 'random_forest'), [1., .5, 0.])


def test_missing_or_unaligned_model_forecasts_fail_instead_of_silent_vote():
    p = pd.DataFrame({'random_forest': [-1.], 'xgboost': [-2.], 'recent_median': [np.nan]})
    with pytest.raises(ValueError):
        consensus.disagreement_multiplier(p, 'random_forest')
    with pytest.raises(ValueError):
        consensus.disagreement_multiplier(p.drop(columns='recent_median'), 'random_forest')


def test_matching_is_nearest_allowed_quantity_not_future_sizing_input():
    q, d = consensus.matching_constant(lambda q: pd.DataFrame({'filled_mwh': [q*16]}), 9.1)
    assert q == .57
    assert d.filled_mwh.sum() == pytest.approx(9.12)


def test_report_insert_is_idempotent_and_preserves_unrelated_content(monkeypatch):
    section = consensus.START+'new comparison'+consensus.END
    monkeypatch.setattr(consensus, 'report_html', lambda: section)
    anchor = '<h2>6. Better sizing needs more than a smoother formula</h2>'
    document = '<style>original</style>original results'+anchor+'unchanged conclusion'
    changed = consensus.insert_report_section(document)
    assert changed.replace(section+'\n', '') == document
    assert consensus.insert_report_section(changed) == changed
