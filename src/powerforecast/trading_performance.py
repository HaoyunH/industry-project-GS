"""Explicit daily trading Sharpe, turnover and capital-reserve accounting."""
import numpy as np
import pandas as pd


def daily_sharpe(daily,annual_days=365,hac_lags=7,capital=5_000_000.):
    """Active-PnL Sharpe: zero cash benchmark, all eligible idle days retained.

    This omits actual funding, collateral yield and broker NAV. Missing source
    dates stay missing; they are not relabeled as no-trade zero returns.
    """
    f=daily[['delivery_date','net_pnl']].copy()
    f.delivery_date=pd.to_datetime(f.delivery_date)
    if f.delivery_date.duplicated().any() or not np.isfinite(f.net_pnl).all() or capital<=0:
        raise ValueError('Invalid daily return ledger')
    f=f.sort_values('delivery_date');r=f.set_index('delivery_date').net_pnl/capital
    n=len(r);sd=float(r.std(ddof=1)) if n>1 else 0.;mean=float(r.mean()) if n else 0.
    plain=np.sqrt(annual_days)*mean/sd if sd>1e-15 else np.nan
    centered=r-r.mean();gamma0=float(np.dot(centered,centered)/n) if n else 0.;lrv=gamma0
    for lag in range(1,hac_lags+1):
        previous=centered.copy();previous.index+=pd.Timedelta(days=lag)
        joined=pd.concat([centered.rename('now'),previous.rename('lag')],axis=1).dropna()
        covariance=float(np.dot(joined['now'],joined['lag'])/n) if n else 0.
        lrv+=2*(1-lag/(hac_lags+1))*covariance
    hac=np.sqrt(annual_days)*mean/np.sqrt(lrv) if lrv>1e-30 else np.nan
    return dict(sharpe_active_daily_annualized=float(plain),sharpe_hac7_annualized=float(hac),
                sharpe_days=n,annualization_days=annual_days,initial_capital=capital,
                return_on_initial_capital=float(f.net_pnl.sum()/capital),
                convention='Daily settlement PnL / fixed initial account; zero cash benchmark; funding/access costs not established')


def capital_statistics(orders,daily,capital=5_000_000.):
    qty=orders.sized_filled_mw.to_numpy()
    da=orders.da_actual.to_numpy();rt=orders.rt_price_usd_mwh.to_numpy()
    outstanding=daily.previous_reserved_stress+daily.submitted_stress
    return dict(initial_account_capital=capital,filled_mwh=float(np.abs(qty).sum()),
        absolute_da_leg_notional=float(np.abs(qty*da).sum()),
        absolute_rt_leg_notional=float(np.abs(qty*rt).sum()),
        two_leg_absolute_turnover=float(np.abs(qty*da).sum()+np.abs(qty*rt).sum()),
        peak_submitted_daily_stress=float(daily.submitted_stress.max()) if len(daily) else 0.,
        peak_combined_reserved_stress=float(outstanding.max()) if len(daily) else 0.,
        average_combined_reserved_stress=float(outstanding.mean()) if len(daily) else 0.,
        reserve_calendar_day_observations=len(daily),
        note='Notional/turnover are not capital invested. Stress reserves are research assumptions, not actual exchange margin.')
