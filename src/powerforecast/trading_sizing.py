"""Past-only, block-level sizing on existing and new next-day auction forecasts.

Research scenarios, not broker-approved margin or execution. No live orders.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]
OLD = BASE/'output/next_day_trading'
OUT = BASE/'output/trading_position_sizing'
POLICIES = ('constant_1mw','inverse_volatility','inverse_variance','edge_over_variance',
            'empirical_tail_budget','fractional_kelly_approx')


def prior_risk(history, issue, side):
    """Full-block payoff distribution preserves correlations among 16 hours."""
    history = history.sort_values('delivery_date')
    known = history.loc[history.available_at_utc.le(issue)].tail(60)
    if len(known) < 20:
        return None
    payoff = known.rt_minus_da_block.to_numpy()*(1 if side=='buy' else -1)-16.
    vol = max(float(np.std(payoff,ddof=1)),25.)
    losses = -payoff
    cutoff = np.quantile(losses,.95)
    es = max(float(losses[losses>=cutoff].mean()),100.)
    return dict(volatility=vol,second_moment=max(float(np.mean(payoff**2)),vol**2),
                empirical_es95=es,history_days=len(known),
                risk_latest_available_at_utc=known.available_at_utc.max())


def desired_mw(policy,risk,edge,ref_vol,capital):
    if policy=='constant_1mw': return 1.
    if policy=='inverse_volatility': return float(np.clip(ref_vol/risk['volatility'],.1,3.))
    if policy=='inverse_variance': return float(np.clip((ref_vol/risk['volatility'])**2,.1,3.))
    if policy=='edge_over_variance':
        return float(np.clip(max(edge,0.)/100.*(ref_vol/risk['volatility'])**2,0.,3.))
    if policy=='empirical_tail_budget':
        return float(np.clip(.0001*capital/risk['empirical_es95'],0.,3.))
    if policy=='fractional_kelly_approx':
        # Quadratic log-growth approximation, not exact Kelly or a guarantee.
        return float(np.clip(.1*capital*max(edge,0.)/risk['second_moment'],0.,3.))
    if policy.startswith('constant_matched_'):
        return float(policy.removeprefix('constant_matched_'))
    raise ValueError(policy)


def size_replay(orders,history,policy,side,threshold,ref_vol,*,capital=5000000.,
                granularity=.01,cost=1.,enforce_stress=True,cash_delay_days=7,risk_cache=None,
                sizing_schedule=None,rt_stress_high=5000.):
    """Single shared quantity across submitted peak hours; fills remain partial.

    Block stress uses every submitted hour at its limit, a $5 fee cushion and
    scenarios RT=-250/5000. Reserve that stress against a synthetic capital
    account for 7 calendar days, not an assertion of actual ERCOT cash dates.
    """
    if granularity<=0 or capital<=0 or cash_delay_days<1 or not np.isfinite(rt_stress_high) or rt_stress_high<=0:
        raise ValueError('Invalid account/quantity assumptions')
    if side not in ('buy','sell','auto'):raise ValueError('Invalid trade direction')
    f = orders.copy().sort_values(['delivery_date','hour_ending'])
    required = ['delivery_date','issue_at_utc','order_mw','limit_usd_mwh','filled_mw',
                'predicted_spread','da_actual','rt_price_usd_mwh']
    if f[required].isna().any().any(): raise ValueError('Incomplete order evidence')
    for c in ('issue_at_utc','delivery_start_utc'):
        if c in f: f[c] = pd.to_datetime(f[c],utc=True)
    f['delivery_date'] = pd.to_datetime(f.delivery_date)
    balance,peak=capital,capital
    pending=[]
    day_rows=[]
    schedule=None
    if sizing_schedule is not None:
        schedule=sizing_schedule.copy()
        schedule['delivery_date']=pd.to_datetime(schedule.delivery_date)
        if schedule.delivery_date.duplicated().any():raise ValueError('Duplicate sizing day')
        schedule=schedule.set_index('delivery_date')
    for day,g in f.groupby('delivery_date',sort=True):
        day_side=side
        if side=='auto':
            if 'decision_side' not in g or g.decision_side.nunique()!=1:
                raise ValueError('One predeclared trade direction is required per day')
            day_side=g.decision_side.iloc[0]
            if day_side not in ('buy','sell'):raise ValueError('Invalid daily direction')
            active_sign=g.loc[g.order_mw.ne(0),'order_mw']
            if not ((active_sign>0).all() if day_side=='buy' else (active_sign<0).all()):
                raise ValueError('Order sign disagrees with predeclared direction')
        issue=g.issue_at_utc.iloc[0]
        if g.issue_at_utc.nunique()!=1 or len(g)!=16: raise ValueError('Expected complete 16-hour peak block')
        if not (g.delivery_start_utc>issue).all(): raise ValueError('Decision after delivery')
        released=[p for p in pending if p['cash_at']<=issue]
        for p in released:
            balance+=p['pnl']
            peak=max(peak,balance)
        pending=[p for p in pending if p['cash_at']>issue]
        risk=(risk_cache[(issue,day_side)] if risk_cache is not None else prior_risk(history,issue,day_side))
        raw_edge=(1 if day_side=='buy' else -1)*g.predicted_spread.mean()*16.-16.
        if schedule is not None:
            instruction=schedule.loc[day]
            for clock in ['sizing_issue_at_utc','training_labels_latest_available_at_utc','state_available_at_utc']:
                stamp=pd.Timestamp(instruction[clock])
                if pd.isna(stamp) or stamp>issue:raise ValueError('Sizing used unavailable information: '+clock)
            requested=float(instruction.requested_mw)
            if not np.isfinite(requested) or not 0<=requested<=3.:raise ValueError('Invalid mathematical sizing quantity')
        else:
            requested=desired_mw(policy,risk,raw_edge,ref_vol,capital) if risk else 0.
        active=g.order_mw.ne(0).to_numpy()
        per_hour=(np.maximum(g.limit_usd_mwh.to_numpy()+250.,0.) if day_side=='buy'
                  else np.maximum(rt_stress_high-g.limit_usd_mwh.to_numpy(),0.))+5.
        unit_stress=float(per_hour[active].sum())
        reserved=sum(p['reserve'] for p in pending)
        available=max(balance-reserved,0.)
        # Daily 2% budget and total 10% committed-capital budget. Do not net
        # opposite or correlated hours to obtain imaginary diversification.
        cap=min(.02*max(balance,0.),max(.1*max(balance,0.)-reserved,0.),available)
        permitted=min(requested,cap/unit_stress) if enforce_stress and unit_stress>0 else requested
        quantity=np.floor((max(permitted,0.)+1e-12)/granularity)*granularity
        if not active.any() or balance<.9*peak: quantity=0.
        # A cutoff-available zero-signal means zero quantity, not missing data.
        fill=quantity*g.filled_mw.to_numpy()
        net=fill*(g.rt_price_usd_mwh.to_numpy()-g.da_actual.to_numpy())-np.abs(fill)*cost
        reserve=quantity*unit_stress
        cash_at=(pd.Timestamp(day)+pd.Timedelta(days=cash_delay_days,hours=12)).tz_localize('America/Chicago').tz_convert('UTC')
        if quantity>0:
            pending.append(dict(cash_at=cash_at,pnl=float(net.sum()),reserve=reserve))
        f.loc[g.index,'sized_order_mw']=quantity*g.order_mw.to_numpy()
        f.loc[g.index,'sized_filled_mw']=fill
        f.loc[g.index,'sized_net_pnl']=net
        day_rows.append(dict(delivery_date=day,issue_at_utc=issue,policy=policy,side=day_side,
            desired_mw=requested,submitted_mw=quantity if active.any() else 0.,
            filled_mwh=float(np.abs(fill).sum()),net_pnl=float(net.sum()),
            cash_before_order=balance,previous_reserved_stress=reserved,available_risk_budget=cap,
            submitted_stress=reserve,forecast_edge_per_block=raw_edge,cash_available_at_utc=cash_at,
            **(risk or dict(volatility=np.nan,empirical_es95=np.nan,history_days=0,
                          risk_latest_available_at_utc=pd.NaT))))
    d=pd.DataFrame(day_rows)
    return f,d


def metrics(d):
    v=d.net_pnl.to_numpy();eq=np.r_[0.,v.cumsum()]
    loss=-v
    es=float(np.sort(loss)[-max(1,int(np.ceil(len(v)*.05))):].mean()) if len(v) else 0.
    return dict(days=len(d),trade_days=int(d.filled_mwh.gt(0).sum()),net_pnl=float(v.sum()),
        worst_day=float(v.min()) if len(v) else 0.,
        max_drawdown=float((np.maximum.accumulate(eq)-eq).max()),
        es95_daily_loss=es,filled_mwh=float(d.filled_mwh.sum()),
        net_per_filled_mwh=float(v.sum()/d.filled_mwh.sum()) if d.filled_mwh.sum()>0 else np.nan,
        avg_submitted_mw=float(d.submitted_mw.mean()),
        profit_excluding_best_day=float(v.sum()-max(v.max(),0)) if len(v) else 0.,
        daily_profit_over_std=float(v.mean()/v.std(ddof=1)) if len(v)>1 and v.std(ddof=1)>0 else np.nan)


def block_history():
    # The original forecasts cover only 2024/25. Use the raw official archive
    # for earlier completed-day risk history and retain missing-day exclusions.
    from .hourly_price_challengers import archive_series
    rt,da=archive_series(BASE/'output/rt15')
    p=pd.concat([rt.rename('rt'),da.rename('da')],axis=1).dropna()
    local=p.index.tz_convert('America/Chicago')
    p=p.loc[(local.hour>=6)&(local.hour<22)].copy()
    p['delivery_date']=local[(local.hour>=6)&(local.hour<22)].tz_localize(None).normalize()
    h=p.groupby('delivery_date').agg(rt_minus_da_block=('rt','sum'),da_total=('da','sum'),hours=('rt','size'))
    h=h.loc[h.hours.eq(16)].copy()
    h.rt_minus_da_block-=h.da_total
    h=h.reset_index()
    h['available_at_utc']=pd.DatetimeIndex(h.delivery_date+pd.Timedelta(days=1,hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
    return h


def run(extra_orders=None):
    OUT.mkdir(parents=True,exist_ok=True)
    history=block_history()
    history.to_csv(OUT/'market_risk_history.csv',index=False)
    # Calibrate the target volatility in the development year, freeze for 2025.
    # A full-year 2023 standard deviation was dominated by that year's scarcity
    # shocks and caused nearly every inverse-volatility order to hit its cap.
    # Median rolling risk is a prespecified robust calibration, not a 2025 fit.
    calibration=[]
    for day in history.loc[history.delivery_date.dt.year.eq(2024),'delivery_date']:
        issue=(pd.Timestamp(day)-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
        r=prior_risk(history,issue,'sell')
        if r:calibration.append(r['volatility'])
    ref_vol=max(float(np.median(calibration)),25.)
    thresholds={r['model']:r['threshold'] for r in json.loads((OLD/'run.json').read_text())['thresholds']}
    rows=[];normalizations=[]
    risk_cache={}
    for day in pd.date_range('2024-01-01','2025-12-31'):
        issue=(day-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
        for side in ('buy','sell'):risk_cache[(issue,side)]=prior_risk(history,issue,side)
    input_dirs=[OLD]+([Path(extra_orders)] if extra_orders else [])
    for input_dir in input_dirs:
        if (input_dir/'run.json').exists():
            for r in json.loads((input_dir/'run.json').read_text()).get('thresholds',[]):
                thresholds[r['model']]=r['threshold']
        paths=sorted(input_dir.glob('*_2025_orders.csv'))
        for path in paths:
            name=path.name.removesuffix('_2025_orders.csv')
            if '_matched' in name:
                # Separate 31-day / constant-fleet identifiability diagnostic,
                # not a matched full-history candidate for the primary ranking.
                continue
            validation_path=input_dir/f'{name}_2024_orders.csv'
            if not validation_path.exists():continue
            side='sell' if name.startswith('sell_') else 'buy'
            threshold=thresholds.get(name,0.)
            validation=pd.read_csv(validation_path)
            evaluation=pd.read_csv(path)
            for policy in POLICIES:
                _,cal=size_replay(validation,history,policy,side,threshold,ref_vol,risk_cache=risk_cache)
                # Freeze an exposure-matched constant using selection-year
                # submitted quantities, not tomorrow fills or 2025 averages.
                active=validation.groupby('delivery_date').order_mw.apply(lambda z:z.ne(0).any())
                matching=cal.loc[cal.delivery_date.isin(pd.to_datetime(active[active].index)),'submitted_mw'].mean()
                matching=0. if not np.isfinite(matching) else float(matching)
                normalizations.append(dict(model=name,policy=policy,constant_mw_from_2024=matching))
                for policy_name,actual_policy in [(policy,policy),(policy+'_matched_constant',f'constant_matched_{matching}')]:
                    for grain in (.01,1.):
                        ledger,daily=size_replay(evaluation,history,actual_policy,side,threshold,ref_vol,granularity=grain,risk_cache=risk_cache)
                        rows.append(dict(model=name,policy=policy_name,granularity_mw=grain,capital=5000000.,cost=1.,**metrics(daily)))
                        if not policy_name.endswith('_matched_constant') and grain==.01:
                            ledger.to_csv(OUT/f'{name}_{policy}_orders.csv',index=False)
                            daily.to_csv(OUT/f'{name}_{policy}_daily.csv',index=False)
                # Cost sensitivity and 100k feasibility; the signal/price limits
                # stay frozen, while loss halts may legitimately change orders.
                for capital,cost in [(5000000.,5.),(100000.,1.)]:
                    _,daily=size_replay(evaluation,history,policy,side,threshold,ref_vol,capital=capital,cost=cost,risk_cache=risk_cache)
                    rows.append(dict(model=name,policy=policy,granularity_mw=.01,capital=capital,cost=cost,**metrics(daily)))
    pd.DataFrame(rows).to_csv(OUT/'sizing_metrics.csv',index=False)
    pd.DataFrame(normalizations).to_csv(OUT/'matched_exposure_calibration.csv',index=False)
    (OUT/'sizing_rules.json').write_text(json.dumps(dict(policies=POLICIES,reference_vol_2024_median=ref_vol,
        daily_stress_budget=.02,total_reserved_budget=.10,max_desired_mw=3.,
        risk_lookback_completed_days=60,loss_tail_confidence=.95,base_capital=5000000.,
        empirical_tail_budget_fraction=.0001,kelly_fraction=.1,calibration='2024, frozen before 2025',
        unit_scenarios=[-250,5000],cash_delay_calendar_days=7,
        limitations=['0.01MW is a research granularity, not a verified venue minimum.',
        'Integer 1MW is a sensitivity, not a futures execution backtest.',
        '7-day cash lock is assumed, not official settlement dates or daily margin marks.',
        'Archive original-price vintages are not fully certified.',
        '2025 has been examined before; new sizing comparisons are exploratory.',
        'Inverse-variance and Kelly rules borrow ideas from general portfolio research, not ERCOT guarantees.']),indent=2))
    print(pd.DataFrame(rows).loc[lambda z:(z.granularity_mw==.01)&(z.capital==5000000.)&(z.cost==1.)&~z.policy.str.endswith('_matched_constant'),
        ['model','policy','net_pnl','max_drawdown','worst_day','avg_submitted_mw']].to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--extra-orders',type=Path)
    args=p.parse_args();run(args.extra_orders)
