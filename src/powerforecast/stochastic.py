"""Price-residual stochastic diagnostics and calibrated scenario distributions."""
import json
import warnings
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from statsmodels.stats.diagnostic import acorr_ljungbox,het_arch
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
from arch import arch_model
from .config import ROOT,PROCESSED
from .benchmark import canonical_load,model_predict,score,SEED

def run_stochastic():
    out=ROOT/'reports'/'stochastic'
    out.mkdir(parents=True,exist_ok=True)
    frame=canonical_load().merge(pd.read_parquet(PROCESSED/'north_hub_prices.parquet'),
       on=['delivery_date','hour_ending','repeat'],validate='one_to_one')
    frame['target']=frame.price_usd_mwh
    train=frame[frame.delivery_date.le('2023-12-31')]
    cal=frame[frame.delivery_date.dt.year.eq(2024)]
    test=frame[frame.delivery_date.between('2025-02-01','2025-12-31')]
    seasonal=model_predict('fourier_ridge',train,pd.concat([train,cal,test]))
    residual=train.target.to_numpy()-seasonal[:len(train)]
    x,y=residual[:-1],residual[1:]
    rho=float(np.dot(x-x.mean(),y-y.mean())/np.dot(x-x.mean(),x-x.mean()))
    if not 0<rho<1:
        raise ValueError('Estimated residual AR parameter is not OU-compatible')
    mu=float((y-rho*x).mean()/(1-rho))
    innovation=y-mu-rho*(x-mu)
    sigma=float(np.std(innovation,ddof=1))
    kappa=float(-np.log(rho))
    rng=np.random.default_rng(SEED)
    n=5000
    steps=64
    ou=np.full(n,mu)
    jump=ou.copy()
    sample=[]
    threshold=float(np.quantile(np.abs(innovation),.99))
    jumps=innovation[np.abs(innovation)>threshold]
    probability=float(len(jumps)/len(innovation))
    bulk=innovation[np.abs(innovation)<=threshold]
    bulk_mean=float(bulk.mean())
    bulk_sd=float(bulk.std(ddof=1))
    # Burn-in obtains a stationary residual distribution; this is not an
    # invented recent market state or an operational forecasting claim.
    for step in range(steps+1000):
        ou=mu+rho*(ou-mu)+rng.normal(0,sigma,n)
        jump=mu+rho*(jump-mu)+rng.normal(bulk_mean,bulk_sd,n)
        hit=rng.random(n)<probability
        jump[hit]+=rng.choice(jumps,size=int(hit.sum()),replace=True)-bulk_mean
        if step>=1000:
            sample.append(pd.DataFrame({'horizon_hour':step-999,'path':np.arange(n),'ou_residual_usd_mwh':ou,'jump_residual_usd_mwh':jump}))
    scenarios=pd.concat(sample,ignore_index=True)
    scenarios.to_parquet(out/'residual_scenarios.parquet',index=False)
    scenarios.groupby('horizon_hour')[['ou_residual_usd_mwh','jump_residual_usd_mwh']].quantile([.05,.5,.95]).to_csv(out/'scenario_quantiles.csv')
    scaled=innovation/100
    with warnings.catch_warnings(record=True) as caught:
        fit=arch_model(scaled,mean='Zero',vol='GARCH',p=1,q=1,dist='t',rescale=False).fit(disp='off',show_warning=False)
    params=fit.params.to_dict()
    if fit.convergence_flag != 0:
        raise ValueError('GARCH optimization did not converge')
    persistence=float(params['alpha[1]']+params['beta[1]'])
    if persistence >=1:
        # The valid result is a nonstationarity diagnostic; do not manufacture
        # an unconditional finite variance from an integrated-volatility fit.
        garch_note='Nonstationary GARCH persistence; no unconditional interval exported'
        garch_dist=None
    else:
        var=float(params['omega']/(1-persistence))*10000
        garch_dist=student_t.rvs(df=params['nu'],size=n,random_state=rng)*np.sqrt(var*(params['nu']-2)/params['nu'])
        garch_dist=garch_dist/np.sqrt(1-rho*rho)
        garch_note='Stationary Student-t GARCH innovation variance propagated through AR(1); unconditional long-horizon approximation'
    distributions={'seasonal_ou':scenarios.loc[scenarios.horizon_hour.eq(64),'ou_residual_usd_mwh'].to_numpy(),
                   'seasonal_jump':scenarios.loc[scenarios.horizon_hour.eq(64),'jump_residual_usd_mwh'].to_numpy()}
    if garch_dist is not None:
        distributions['ar_garch']=garch_dist
    forecasts=[]
    metrics=[]
    cal_season=seasonal[len(train):len(train)+len(cal)]
    test_season=seasonal[len(train)+len(cal):]
    for name,dist in distributions.items():
        low,center,high=np.quantile(dist,[.05,.5,.95])
        conformity=np.maximum.reduce([cal_season+low-cal.target.to_numpy(),cal.target.to_numpy()-cal_season-high,np.zeros(len(cal))])
        correction=np.quantile(conformity,min(1,np.ceil((len(cal)+1)*.9)/len(cal)),method='higher')
        pred=test_season+center
        lower,upper=test_season+low-correction,test_season+high+correction
        rows=test[['delivery_date','delivery_start_utc','issue_at_utc','hour_ending','repeat']].copy()
        rows['actual'],rows['prediction'],rows['lower90'],rows['upper90']=test.target.to_numpy(),pred,lower,upper
        rows['model']=name
        forecasts.append(rows)
        metrics.append({'model':name,**score(rows.actual,pred,lower,upper)})
    pd.concat(forecasts).to_csv(out/'predictions.csv',index=False)
    pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
    # Regime estimates on daily residual means have their own explicit grain.
    daily=pd.DataFrame({'day':train.delivery_date.to_numpy(),'residual':residual}).groupby('day').residual.mean()/100
    np.random.seed(SEED)
    with warnings.catch_warnings(record=True) as caught:
        markov=MarkovRegression(np.arcsinh(daily.to_numpy()),k_regimes=3,trend='c',switching_variance=True).fit(maxiter=500,em_iter=20,search_reps=5,search_iter=10,disp=False)
    converged=bool(markov.mle_retvals.get('converged',False))
    probabilities=pd.DataFrame(np.asarray(markov.filtered_marginal_probabilities),columns=['regime_0','regime_1','regime_2'])
    probabilities['delivery_date']=daily.index.to_numpy()
    probabilities.to_csv(out/'filtered_daily_regimes.csv',index=False)
    transition=np.asarray(markov.regime_transition)[:,:,0]
    pd.DataFrame(transition).to_csv(out/'daily_regime_transition.csv',index=False)
    diagnostics=acorr_ljungbox(innovation,lags=[24,168],return_df=True)
    diagnostics.to_csv(out/'residual_ljung_box.csv')
    arch_stat=het_arch(innovation,nlags=24)
    summary={'rho_hourly':rho,'kappa_per_hour':kappa,'half_life_hours':float(np.log(2)/kappa),
       'ou_mean_residual_usd_mwh':mu,'innovation_sd_usd_mwh':sigma,'jump_probability_per_hour':probability,
       'jump_rule':'abs AR innovation exceeds training 99th percentile; empirical constant-intensity mixture, not structural jumps',
       'jump_threshold_usd_mwh':threshold,'garch':params,'garch_persistence':persistence,'garch_interpretation':garch_note,
       'garch_convergence_flag':int(fit.convergence_flag),'arch_lm_pvalue':float(arch_stat[1]),
       'markov_daily_converged':converged,'markov_note':'Three regimes fitted to asinh(daily mean residual /100), not hourly forecasts. Training-only filtered probabilities. States are unlabeled statistical components.',
       'seed':SEED,'simulation_paths':n,'horizon_hours':steps,'stationary_burnin_hours':1000,
       'status':'Retrospective final-archive stochastic price-residual study; state-dependent jumps require forecast stress inputs'}
    (out/'parameters.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    return out
