import numpy as np
import pandas as pd
import pytest
from powerforecast.regional_load import use_regional_load, FORECASTS
from powerforecast.regional_history import ZONES
from powerforecast.config import DATA


def test_price_load_is_the_sum_and_net_load_is_recomputed():
    frame = pd.read_parquet(DATA / 'feature_store/own_physical_forecasts.parquet').iloc[:48].copy()
    result = use_regional_load(frame)
    np.testing.assert_allclose(result.forecast_load_mw, result[['forecast_' + z + '_mw' for z in ZONES]].sum(axis=1))
    np.testing.assert_allclose(result.forecast_net_load_mw, result.forecast_load_mw-result.forecast_wind_mw-result.forecast_solar_mw)
    np.testing.assert_array_equal(result.forecast_wind_mw, frame.forecast_wind_mw)
    np.testing.assert_array_equal(result.forecast_solar_mw, frame.forecast_solar_mw)


def test_regional_load_fails_if_labels_were_unpublished_or_in_sample():
    frame = pd.read_parquet(DATA / 'feature_store/own_physical_forecasts.parquet').iloc[:24].copy()
    forecasts = pd.read_parquet(FORECASTS)
    forecasts['load_labels_available_at_utc'] = pd.Timestamp('2030-01-01', tz='UTC')
    with pytest.raises(ValueError, match='unavailable'): use_regional_load(frame, forecasts)
    forecasts = pd.read_parquet(FORECASTS)
    forecasts['load_train_end_utc'] = pd.Timestamp('2030-01-01', tz='UTC')
    with pytest.raises(ValueError, match='In-sample'): use_regional_load(frame, forecasts)


def test_no_silent_fallback_to_direct_forecast():
    frame = pd.read_parquet(DATA / 'feature_store/own_physical_forecasts.parquet').iloc[:24].copy()
    forecasts = pd.read_parquet(FORECASTS)
    forecasts = forecasts.loc[~forecasts.delivery_start_utc.isin(frame.delivery_start_utc)]
    with pytest.raises(ValueError, match='Missing regional'): use_regional_load(frame, forecasts)


def test_summed_forecasts_match_load_comparison():
    from powerforecast.config import ROOT
    forecasts = pd.read_parquet(FORECASTS)
    comparison = pd.read_parquet(ROOT / 'reports/regional_history/load_predictions.parquet')
    comparison = comparison.loc[comparison.target.eq('bottom_up_system_load') & comparison.version.eq('with_regions')]
    result = forecasts.merge(comparison[['delivery_start_utc', 'prediction']], on='delivery_start_utc', validate='one_to_one')
    assert len(result) == len(comparison) == 16032
    np.testing.assert_allclose(result.forecast_load_mw, result.prediction, rtol=0, atol=1e-7)
