"""Frozen strategy parity and point-in-time rejection, without retraining."""
import numpy as np
import pandas as pd
import pytest
from powerforecast.trading_strategy_inference import DEFAULT,predict,propose_sell_orders


def example():
    return pd.read_csv(DEFAULT/'example_as_of_features.csv')


def test_random_forest_frozen_proposals_match_saved_historical_orders():
    f=example();actual=predict(f,'random_forest')
    expected=pd.read_csv(DEFAULT/'example_expected_orders.csv')
    np.testing.assert_allclose(actual.predicted_rt,expected.predicted_rt,rtol=1e-12)
    np.testing.assert_allclose(actual.predicted_spread,expected.predicted_spread,rtol=1e-12)
    np.testing.assert_allclose(actual.research_order_mw,expected.order_mw)
    np.testing.assert_allclose(actual.sell_limit_usd_mwh,expected.limit_usd_mwh,rtol=1e-12)


def test_xgboost_frozen_proposals_match_saved_historical_orders():
    actual = predict(example(), 'xgboost')
    expected = pd.read_csv(DEFAULT/'evidence/sell_xgboost_constant_1mw_orders.csv',
                           parse_dates=['delivery_start_utc']).set_index('delivery_start_utc')
    expected = expected.loc[actual.delivery_start_utc]
    for predicted, saved in [('predicted_rt', 'predicted_rt'),
                             ('predicted_spread', 'predicted_spread'),
                             ('research_order_mw', 'order_mw'),
                             ('sell_limit_usd_mwh', 'limit_usd_mwh')]:
        # The reference CSV stores XGBoost's float32 predictions as rounded decimals.
        np.testing.assert_allclose(actual[predicted], expected[saved],
                                   rtol=2*np.finfo(np.float32).eps, atol=1e-6)


def test_inference_never_reads_realized_targets():
    f=example();base=predict(f,'recent_median')
    f['da_actual']=1e10;f['rt_price_usd_mwh']=-1e10
    pd.testing.assert_frame_equal(base,predict(f,'recent_median'))


def test_future_and_naive_input_clocks_are_rejected():
    f=example();f['latest_input_available_at_utc']=pd.to_datetime(f.issue_at_utc,utc=True)+pd.Timedelta(seconds=1)
    with pytest.raises(ValueError,match='Unavailable'):predict(f,'recent_median')
    f=example();f['latest_input_available_at_utc']='2025-08-11 09:00:00'
    with pytest.raises(ValueError,match='offset'):predict(f,'recent_median')


def test_incomplete_and_duplicated_blocks_are_rejected():
    f=example()
    with pytest.raises(ValueError,match='HE07'):predict(f.iloc[:-1],'recent_median')
    with pytest.raises(ValueError,match='duplicate'):predict(pd.concat([f,f.iloc[:1]]),'recent_median')


def test_intrahour_delivery_cannot_masquerade_as_whole_peak_hour():
    f=example();f['delivery_start_utc']=pd.to_datetime(f.delivery_start_utc,utc=True)+pd.Timedelta(minutes=5)
    with pytest.raises(ValueError,match='hourly delivery'):predict(f,'recent_median')


def test_later_model_cannot_forecast_before_its_training_labels():
    f=example()
    for name in ['delivery_start_utc','issue_at_utc','latest_input_available_at_utc']:
        f[name]=pd.to_datetime(f[name],utc=True)-pd.Timedelta(days=3*365)
    with pytest.raises(ValueError,match='not trained'):predict(f,'random_forest')


def test_selected_buffer_cannot_be_used_during_its_selection_year():
    f=example()
    for name in ['delivery_start_utc','issue_at_utc','latest_input_available_at_utc']:
        f[name]=pd.to_datetime(f[name],utc=True)-pd.Timedelta(days=365)
    with pytest.raises(ValueError,match='threshold selection'):predict(f,'recent_median')
