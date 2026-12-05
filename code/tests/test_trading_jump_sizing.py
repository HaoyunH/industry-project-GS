import numpy as np
import pandas as pd
import pytest
from powerforecast.trading_jump_sizing import ou_moments,simulate_transition,hit_statistics
from powerforecast.trading_sizing import size_replay
from test_trading_sizing import history,orders


def test_exact_ou_jump_simulation_matches_conditional_moments():
    p=dict(kappa_per_day=.5,sigma_per_sqrt_day=3.,lambda_per_day=.07,jump_mean=-40.,jump_sd=25.)
    state=8.;h=2.;m=ou_moments(p,h)
    values=simulate_transition(p,state,h,np.random.default_rng(17),n=200000)
    mean=m['rho']*state+m['jump_mean']
    var=m['brownian_variance']+m['jump_variance']
    assert abs(values.mean()-mean)<.2
    assert abs(values.var()-var)/var<.04


def test_gaussian_case_has_no_jump_mean_or_variance():
    p=dict(kappa_per_day=.25,sigma_per_sqrt_day=2.,lambda_per_day=0.,jump_mean=-100.,jump_sd=20.)
    m=ou_moments(p,2.)
    assert m['jump_mean']==m['jump_variance']==0.
    assert abs(m['rho']-np.exp(-.5))<1e-12


def test_arithmetic_brownian_compound_poisson_limit():
    p=dict(kappa_per_day=0.,sigma_per_sqrt_day=3.,lambda_per_day=.1,jump_mean=-10.,jump_sd=5.)
    m=ou_moments(p,2.)
    assert m['rho']==1.
    assert m['brownian_variance']==18.
    assert m['jump_mean']==-2.
    assert m['jump_variance']==25.


def test_hit_ratios_exclude_no_fill_but_keep_break_even_in_denominator():
    d=pd.DataFrame(dict(filled_mwh=[1.,1.,1.,0.],net_pnl=[10.,-20.,0.,0.]))
    o=pd.DataFrame(dict(sized_filled_mw=[-1.,-1.,-1.,0.],sized_net_pnl=[10.,-20.,0.,0.]))
    s=hit_statistics(d,o)
    assert s['traded_days']==3 and s['daily_hit_ratio']==1/3
    assert s['filled_hour_hit_ratio']==1/3 and s['profit_factor']==.5


def test_future_parameter_fit_cannot_size_todays_orders():
    f=orders(1)
    issued=f.issue_at_utc.iloc[0]
    schedule=pd.DataFrame([dict(delivery_date=f.delivery_date.iloc[0],requested_mw=1.,
        sizing_issue_at_utc=issued,training_labels_latest_available_at_utc=issued+pd.Timedelta(hours=1),
        state_available_at_utc=issued)])
    with pytest.raises(ValueError,match='unavailable information'):
        size_replay(f,history(),'mathematical','sell',5.,100.,sizing_schedule=schedule)
    schedule['training_labels_latest_available_at_utc']=pd.NaT
    with pytest.raises(ValueError,match='unavailable information'):
        size_replay(f,history(),'mathematical','sell',5.,100.,sizing_schedule=schedule)


def test_precomputed_risk_size_still_obeys_common_account_caps():
    f=orders(1);issued=f.issue_at_utc.iloc[0]
    schedule=pd.DataFrame([dict(delivery_date=f.delivery_date.iloc[0],requested_mw=3.,
        sizing_issue_at_utc=issued,training_labels_latest_available_at_utc=issued,
        state_available_at_utc=issued)])
    _,d=size_replay(f,history(),'mathematical','sell',5.,100.,capital=100000.,sizing_schedule=schedule)
    assert 0<d.submitted_mw.iloc[0]<.1
    assert d.submitted_stress.iloc[0]<=2000.
