import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from powerforecast.trading_walkforward import two_step_state_prediction,fold_masks,readiness,select_margins
from powerforecast.next_day_trading import auction_replay
from test_trading_sizing import orders


def test_ar_two_step_state_matches_past_only_forecast_and_ignores_future():
    rng=np.random.default_rng(17);y=rng.normal(size=100)+30
    params=ARIMA(y[:40],order=(1,0,1),trend='c').fit().params
    complete=ARIMA(y,order=(1,0,1),trend='c').filter(params)
    expected=ARIMA(y[:71],order=(1,0,1),trend='c').filter(params).forecast(2)[-1]
    assert np.isclose(two_step_state_prediction(complete,70),expected)
    y[71:]=1e9
    changed=ARIMA(y,order=(1,0,1),trend='c').filter(params)
    assert np.isclose(two_step_state_prediction(changed,70),expected)


def test_annual_folds_purge_training_and_validation_label_readiness():
    days=pd.date_range('2021-01-01','2023-12-31')
    f=pd.DataFrame(dict(delivery_date=days,labels_available_at_utc=readiness(days),
        issue_at_utc=(days-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_localize('America/Chicago').tz_convert('UTC')))
    tr,v,t=fold_masks(f,2023)
    assert f.loc[tr,'delivery_date'].max()==pd.Timestamp('2021-12-30')
    assert f.loc[v,'delivery_date'].max()==pd.Timestamp('2022-12-30')
    assert f.loc[tr,'labels_available_at_utc'].max()<=f.loc[v,'issue_at_utc'].min()
    assert f.loc[v,'labels_available_at_utc'].max()<=f.loc[t,'issue_at_utc'].min()


def test_validation_threshold_score_matches_uncapped_auction():
    f=orders(3);f['predicted_rt']=30.;f['predicted_spread']=-12.
    choices,scores=select_margins(f)
    for row in scores:
        _,daily=auction_replay(f,row['threshold'],side=row['side'],capital=5000000.)
        assert np.isclose(row['pnl'],daily.net_pnl.sum())
    assert choices['buy']['enabled'] is False


def test_older_positive_price_stress_reduces_exposure():
    from powerforecast.trading_sizing import size_replay
    from test_trading_sizing import history
    _,low=size_replay(orders(),history(),'constant_1mw','sell',0.,100.,capital=100000.)
    _,high=size_replay(orders(),history(),'constant_1mw','sell',0.,100.,capital=100000.,rt_stress_high=9000.)
    assert (high.submitted_mw<=low.submitted_mw).all()
