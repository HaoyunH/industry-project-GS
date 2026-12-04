"""Seasonal OU / OU-jump risk fits, hit ratios, and past-only sizing tests.

Models the daily North Hub peak-average DA-minus-RT difference, in $/MWh.
The jump likelihood moment-matches random within-day jump times. Simulation
uses exact OU decay, Brownian variance and compound-Poisson jump times.
"""
import json
import math
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp,gammaln
from sklearn.linear_model import HuberRegressor

from .trading_sizing import BASE,OUT as PREVIOUS,prior_risk,size_replay,metrics

OUT=BASE/'output/trading_jump_sizing'
MODELS=('sell_random_forest','sell_xgboost','sell_lightgbm','sell_recent','sell_lstm')
POLICIES=('gaussian_ou_volatility','jump_ou_volatility','jump_tail_budget','jump_probability_gate')


def hit_statistics(daily,orders):
    d=daily.loc[daily.filled_mwh.gt(0),'net_pnl']
    h=orders.loc[orders.sized_filled_mw.ne(0),'sized_net_pnl']
    positive=d[d>1e-9];negative=d[d<-1e-9]
    return dict(traded_days=len(d),winning_days=int((d>1e-9).sum()),losing_days=len(negative),
        breakeven_days=int((np.abs(d)<=1e-9).sum()),
        daily_hit_ratio=float((d>1e-9).mean()) if len(d) else np.nan,
        filled_hours=len(h),winning_hours=int((h>1e-9).sum()),
        filled_hour_hit_ratio=float((h>1e-9).mean()) if len(h) else np.nan,
        average_winning_day=float(positive.mean()) if len(positive) else np.nan,
        average_losing_day=float(negative.mean()) if len(negative) else np.nan,
        profit_factor=float(positive.sum()/abs(negative.sum())) if len(negative) else np.nan,
        net_pnl=float(d.sum()))


def seasonal_design(dates):
    dates=pd.DatetimeIndex(pd.to_datetime(dates))
    phase=(dates.dayofyear.to_numpy()-1)/365.2425
    return np.column_stack([*[v for k in (1,2) for v in
        (np.sin(2*np.pi*k*phase),np.cos(2*np.pi*k*phase))],
        *[(dates.dayofweek.to_numpy()==k).astype(float) for k in range(1,7)]])


def ou_moments(p,horizon=1.):
    k=p['kappa_per_day'];rho=np.exp(-k*horizon)
    if k<0 or horizon<0:raise ValueError('Invalid mean-reversion speed or horizon')
    b1=horizon if k==0 else -np.expm1(-k*horizon)/k
    b2=horizon if k==0 else -np.expm1(-2*k*horizon)/(2*k)
    return dict(rho=rho,brownian_variance=p['sigma_per_sqrt_day']**2*b2,
        jump_mean=p.get('lambda_per_day',0)*p.get('jump_mean',0)*b1,
        jump_variance=p.get('lambda_per_day',0)*(p.get('jump_sd',0)**2+p.get('jump_mean',0)**2)*b2)


def transition_logpdf(innovation,kappa,sigma,lam,jmean,jsd):
    """Approximate one-day transition mixture, not an exact MLE claim."""
    rho=np.exp(-kappa);a1=-np.expm1(-kappa)/kappa
    a2=-np.expm1(-2*kappa)/(2*kappa)
    counts=np.arange(9)
    weights=counts*np.log(lam)-lam-gammaln(counts+1)
    weights-=logsumexp(weights)
    mean=counts*jmean*a1
    var=sigma*sigma*a2+counts*(jsd*jsd*a2+jmean*jmean*max(a2-a1*a1,0))
    var=np.maximum(var,1e-8)
    density=-.5*(np.log(2*np.pi*var)+(innovation[:,None]-mean[None,:])**2/var[None,:])
    return logsumexp(density+weights[None,:],axis=1)


def fit_models(known):
    known=known.sort_values('delivery_date').tail(730).copy()
    if len(known)<120:raise ValueError('Insufficient completed-day history')
    x=seasonal_design(known.delivery_date);y=known.dart.to_numpy()
    seasonal=HuberRegressor(alpha=1.,max_iter=2000).fit(x,y)
    residual=y-seasonal.predict(x)
    consecutive=pd.to_datetime(known.delivery_date).diff().dt.days.eq(1).to_numpy()[1:]
    previous=residual[:-1][consecutive];following=residual[1:][consecutive]
    sigma0=max(float(np.std(following-previous)),1.)
    def gaussian_loss(z):
        k,sigma=np.exp(z);rho=np.exp(-k);v=sigma*sigma*(-np.expm1(-2*k))/(2*k)
        e=following-rho*previous
        return float(.5*np.sum(np.log(2*np.pi*v)+e*e/v))
    gaussian=minimize(gaussian_loss,np.log([.5,sigma0]),method='L-BFGS-B',
        bounds=[(np.log(.005),np.log(4.)),(np.log(.01),np.log(10000.))])
    kg,sg=np.exp(gaussian.x)
    normal=dict(kappa_per_day=float(kg),sigma_per_sqrt_day=float(sg),lambda_per_day=0.,jump_mean=0.,jump_sd=0.,
        converged=bool(gaussian.success),negative_log_likelihood=float(gaussian.fun))
    scale=max(float(np.std(following)),1.)
    def jump_loss(z):
        k,sigma,lam,jsd=np.exp(z[[0,1,2,4]])
        jm=z[3]*scale
        e=following-np.exp(-k)*previous
        return float(-transition_logpdf(e,k,sigma,lam,jm,jsd).sum())
    bounds=[(np.log(.005),np.log(4.)),(np.log(.01),np.log(10000.)),
            (np.log(.002),np.log(.4)),(-20.,20.),(np.log(.01),np.log(10000.))]
    fits=[]
    for lam in (.03,.12):
        initial=np.array([np.log(kg),np.log(max(sg*.25,.1)),np.log(lam),-1.,np.log(max(scale*2,1.))])
        fits.append(minimize(jump_loss,initial,method='L-BFGS-B',bounds=bounds,options={'maxiter':350}))
    fitted=min(fits,key=lambda r:r.fun)
    k,sigma,lam,jsd=np.exp(fitted.x[[0,1,2,4]])
    jump=dict(kappa_per_day=float(k),sigma_per_sqrt_day=float(sigma),lambda_per_day=float(lam),
        jump_mean=float(fitted.x[3]*scale),jump_sd=float(jsd),converged=bool(fitted.success),
        negative_log_likelihood=float(fitted.fun),
        intensity_at_lower_bound=bool(lam<.0021),intensity_at_upper_bound=bool(lam>.399))
    base=dict(seasonal_intercept=float(seasonal.intercept_),seasonal_coefficients=seasonal.coef_.tolist(),
        training_days=len(known),training_start=str(known.delivery_date.iloc[0]),
        training_end=str(known.delivery_date.iloc[-1]),
        training_labels_latest_available_at_utc=str(known.available_at_utc.max()),
        one_day_transitions=int(consecutive.sum()))
    return {'gaussian':normal,'jump':jump,**base}


def seasonal_value(fit,dates):
    return fit['seasonal_intercept']+seasonal_design(dates)@np.array(fit['seasonal_coefficients'])


def simulate_transition(p,state,horizon,rng,n=12000):
    m=ou_moments(p,horizon)
    values=m['rho']*state+rng.normal(0,np.sqrt(m['brownian_variance']),n)
    if p['lambda_per_day']>0:
        count=rng.poisson(p['lambda_per_day']*horizon,n)
        for j in range(int(count.max())):
            ix=np.flatnonzero(count>j)
            # Conditional on the count, each event occurs uniformly in horizon.
            age=rng.uniform(0,horizon,len(ix))
            values[ix]+=np.exp(-p['kappa_per_day']*age)*rng.normal(p['jump_mean'],p['jump_sd'],len(ix))
    return values


def scenario_library(history,days):
    library={};fits={};records=[];diagnostics=[]
    cached=json.loads((OUT/'fitted_parameters.json').read_text()) if (OUT/'fitted_parameters.json').exists() else {}
    for day in sorted(pd.to_datetime(days).unique()):
        day=pd.Timestamp(day)
        issue=(day-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
        known=history.loc[history.available_at_utc.le(issue)].copy()
        # Monthly refit uses only information known at that month's first issue.
        key=str(issue.tz_convert('America/Chicago').to_period('M'))
        if key not in fits:
            training=known.sort_values('delivery_date').tail(730)
            digest=hashlib.sha256(pd.util.hash_pandas_object(training[['delivery_date','dart','available_at_utc']],index=False).values.tobytes()).hexdigest()
            if key in cached and cached[key].get('training_digest')==digest:
                fits[key]=cached[key]
            else:
                fits[key]=fit_models(known)
                fits[key]['training_digest']=digest
            print('Fitted seasonal OU/jump',key,flush=True)
        fit=fits[key];last=known.sort_values('delivery_date').iloc[-1]
        horizon=float((day-pd.Timestamp(last.delivery_date)).days)
        if horizon<1:raise ValueError('Future state observation')
        state=float(last.dart-seasonal_value(fit,[last.delivery_date])[0])
        seed=int(day.strftime('%Y%m%d'))+17
        entry=dict(sizing_issue_at_utc=issue,
            training_labels_latest_available_at_utc=pd.Timestamp(fit['training_labels_latest_available_at_utc']),
            state_available_at_utc=last.available_at_utc,
            horizon_days=horizon,fit_month=key)
        for kind in ('gaussian','jump'):
            p=fit[kind]
            z=simulate_transition(p,state,horizon,np.random.default_rng(seed))
            moments=ou_moments(p,horizon)
            mean=moments['rho']*state+moments['jump_mean']
            # Recenter risk around the existing ML forecast at each decision.
            # This tests sizing, leaving the point-forecast strategy unchanged.
            entry[kind+'_centered_noise']=z-mean
            entry[kind+'_volatility_block']=16*np.sqrt(moments['brownian_variance']+moments['jump_variance'])
            entry[kind+'_conditional_dart_mean']=float(seasonal_value(fit,[day])[0]+mean)
        entry['jump_converged']=fit['jump']['converged']
        library[day]=entry
        diagnostics.append(dict(delivery_date=day,**{k:v for k,v in entry.items() if not isinstance(v,np.ndarray)}))
    (OUT/'fitted_parameters.json').write_text(json.dumps(fits,indent=2))
    pd.DataFrame(diagnostics).to_csv(OUT/'scenario_diagnostics.csv',index=False)
    # Persist representative risk draws without filling reports with thousands
    # of invented paths masquerading as actual trades.
    for date in ['2025-08-12','2025-11-19']:
        d=pd.Timestamp(date)
        if d in library:
            np.savez_compressed(OUT/f'centered_risk_draws_{date}.npz',
                gaussian=library[d]['gaussian_centered_noise'],jump=library[d]['jump_centered_noise'])
    return library


def make_schedule(orders,library,policy,ref_vol):
    rows=[]
    for day,g in orders.groupby('delivery_date',sort=True):
        day=pd.Timestamp(day);scenario=library[day]
        forecast_dart=-float(g.predicted_spread.mean())
        payoff=16*(forecast_dart+scenario['jump_centered_noise']-1.)
        loss=-payoff;tail=loss[loss>=np.quantile(loss,.95)]
        es=max(float(tail.mean()),100.)
        prob=float((payoff>0).mean())
        if policy=='gaussian_ou_volatility':
            q=ref_vol/max(scenario['gaussian_volatility_block'],25.)
        elif policy=='jump_ou_volatility':
            q=ref_vol/max(scenario['jump_volatility_block'],25.)
        elif policy=='jump_tail_budget':
            q=500./es
        elif policy=='jump_probability_gate':
            q=500./es if prob>=.6 else 0.
        else:raise ValueError(policy)
        if policy!='gaussian_ou_volatility' and not scenario['jump_converged']:q=0.
        q=float(np.clip(q,0,3))
        rows.append(dict(delivery_date=day,requested_mw=q,sizing_issue_at_utc=scenario['sizing_issue_at_utc'],
            training_labels_latest_available_at_utc=scenario['training_labels_latest_available_at_utc'],
            state_available_at_utc=scenario['state_available_at_utc'],probability_fullblock_profit=prob,
            estimated_fullblock_es95=es,model_predicted_dart=forecast_dart,fit_month=scenario['fit_month']))
    return pd.DataFrame(rows)


def paths_for(model,year):
    root=BASE/'output/trading_model_expansion' if model in ('sell_random_forest','sell_xgboost','sell_lstm') else BASE/'output/next_day_trading'
    return root/f'{model}_{year}_orders.csv'


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    # All six earlier sizing policies and every primary model receive explicit
    # win counts. No-fill days/hours are not treated as losses or wins.
    hit_rows=[]
    for path in sorted(PREVIOUS.glob('*_daily.csv')):
        orders_path=path.with_name(path.name.replace('_daily.csv','_orders.csv'))
        if not orders_path.exists():continue
        name=path.name.removesuffix('_daily.csv')
        policy=next((p for p in ['constant_1mw','inverse_volatility','inverse_variance','edge_over_variance','empirical_tail_budget','fractional_kelly_approx'] if name.endswith('_'+p)),None)
        if not policy:continue
        model=name.removesuffix('_'+policy)
        hit_rows.append(dict(model=model,policy=policy,**hit_statistics(pd.read_csv(path),pd.read_csv(orders_path))))
    pd.DataFrame(hit_rows).to_csv(OUT/'existing_strategy_hit_ratios.csv',index=False)
    history=pd.read_csv(PREVIOUS/'market_risk_history.csv')
    history.delivery_date=pd.to_datetime(history.delivery_date)
    history.available_at_utc=pd.to_datetime(history.available_at_utc,utc=True)
    history['dart']=-history.rt_minus_da_block/16.
    union=pd.concat([pd.read_csv(paths_for(model,year),usecols=['delivery_date']) for model in MODELS for year in [2024,2025]])
    library=scenario_library(history,union.delivery_date)
    risk_cache={}
    for day in library:
        issue=library[day]['sizing_issue_at_utc']
        risk_cache[(issue,'sell')]=prior_risk(history,issue,'sell')
    ref_vol=json.loads((PREVIOUS/'sizing_rules.json').read_text())['reference_vol_2024_median']
    results=[];calibration=[]
    for model in MODELS:
        for policy in POLICIES:
            validation=pd.read_csv(paths_for(model,2024));evaluation=pd.read_csv(paths_for(model,2025))
            val_schedule=make_schedule(validation,library,policy,ref_vol)
            _,cal=size_replay(validation,history,policy,'sell',0,ref_vol,risk_cache=risk_cache,sizing_schedule=val_schedule)
            active=validation.groupby('delivery_date').order_mw.apply(lambda z:z.ne(0).any())
            active_days=pd.to_datetime(active[active].index)
            matched=cal.loc[cal.delivery_date.isin(active_days),'submitted_mw'].mean()
            matched=0 if not np.isfinite(matched) else float(matched)
            calibration.append(dict(model=model,policy=policy,constant_matched_mw_from_2024=matched))
            schedule=make_schedule(evaluation,library,policy,ref_vol)
            schedule.to_csv(OUT/f'{model}_{policy}_sizing_schedule.csv',index=False)
            for cost in (1.,5.):
                for grain in (.01,1.):
                    orders,daily=size_replay(evaluation,history,policy,'sell',0,ref_vol,cost=cost,granularity=grain,
                        risk_cache=risk_cache,sizing_schedule=schedule)
                    results.append(dict(model=model,policy=policy,cost=cost,granularity_mw=grain,
                        **{**metrics(daily),**hit_statistics(daily,orders)}))
                    if cost==1 and grain==.01:
                        orders.to_csv(OUT/f'{model}_{policy}_orders.csv',index=False)
                        daily.to_csv(OUT/f'{model}_{policy}_daily.csv',index=False)
                orders,daily=size_replay(evaluation,history,'constant_matched_'+str(matched),'sell',0,ref_vol,cost=cost,risk_cache=risk_cache)
                results.append(dict(model=model,policy=policy+'_matched_constant',cost=cost,granularity_mw=.01,
                    **{**metrics(daily),**hit_statistics(daily,orders)}))
            print('Replayed mathematical sizing',model,policy,flush=True)
    result=pd.DataFrame(results)
    result.to_csv(OUT/'mathematical_sizing_metrics.csv',index=False)
    pd.DataFrame(calibration).to_csv(OUT/'matched_calibration.csv',index=False)
    (OUT/'run.json').write_text(json.dumps(dict(models=MODELS,policies=POLICIES,paths_per_day=12000,
        refit='Monthly with last 730 completed daily observations available at the first issue of each month.',
        target='Peak-average DA-minus-RT $/MWh, not log price; can be negative.',
        seasonal='Robust Fourier annual terms K=2 plus weekday indicators.',
        dynamics='OU diffusion plus uncompensated compound Poisson jumps with normal marks.',
        estimation='Two-stage seasonal fit; approximate transition mixture with moment-matched within-day jump decay.',
        simulation='Exact OU Brownian variance and decay; sampled Poisson event counts and uniform jump times.',
        hybrid='Risk draws recentered around unchanged ML full-block spread predictions; fills not used to size.',
        limits=['2025 previously researched; all new sizing comparisons exploratory.',
        'Daily block model does not resolve intraday spike/reversal timing.',
        'Poisson constant intensity within a monthly fit is not physical event prediction.',
        'Model risk is conditional on estimated parameters; no posterior uncertainty included.',
        'Full-block risk approximates exposure; future auction fill dependence is not jointly modeled.',
        'Inherited synthetic cash/margin/stress and quantity assumptions; no executable contract claim.']),indent=2))
    print(result.loc[result.cost.eq(1)&result.granularity_mw.eq(.01),
        ['model','policy','net_pnl','max_drawdown','daily_hit_ratio','filled_hour_hit_ratio']].to_string(index=False))


if __name__=='__main__':run()
