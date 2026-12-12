"""Earlier-year, annual walk-forward North Hub virtual-auction research.

Final-archive price replay with explicit publication-lag assumptions. Physical
forecasts are excluded rather than backfilled with realized future quantities.
"""
from pathlib import Path
import json,shutil,hashlib
import torch
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression,Ridge,ElasticNet
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from statsmodels.tsa.arima.model import ARIMA
from .hourly_price_challengers import archive_series,market_features,recent_shape
from .benchmark import features
from .trading_latest import complete_hourly,history_from_prices
from .trading_model_expansion import fit_neural
from .next_day_trading import auction_replay,THRESHOLDS,audit_inputs
from .trading_two_sided import combine_orders
from .trading_sizing import size_replay,prior_risk,metrics
from .trading_jump_sizing import hit_statistics
from .trading_performance import daily_sharpe

BASE=Path(__file__).resolve().parents[2]
OUT=BASE/'output/trading_walkforward'
MODELS=['median_recent_27days','median_weekday_4weeks','median_weekday_full',
        'ols_calendar','ols_fourier','ols_dynamic','ridge','elastic_net','random_forest',
        'lightgbm','xgboost','ann','rnn','lstm','ar1','arma11']


def readiness(days):
    return pd.DatetimeIndex(pd.to_datetime(days)+pd.Timedelta(days=1,hours=9)).tz_localize('America/Chicago').tz_convert('UTC')


def before_operating_year(series,year):
    return series.loc[series.index.tz_convert('America/Chicago').year<year]


def fold_masks(f,year):
    validation=f.delivery_date.dt.year.eq(year-1)
    testing=f.delivery_date.dt.year.eq(year)
    first_validation=f.loc[validation,'issue_at_utc'].min()
    first_test=f.loc[testing,'issue_at_utc'].min()
    training=f.delivery_date.dt.year.between(max(2011,year-4),year-2)&f.labels_available_at_utc.le(first_validation)
    validation &= f.labels_available_at_utc.le(first_test)
    if not training.any() or not validation.any() or not testing.any():raise ValueError('Empty walk-forward fold')
    assert f.loc[training,'labels_available_at_utc'].max()<=first_validation
    assert f.loc[validation,'labels_available_at_utc'].max()<=first_test
    return training,validation,testing


def build_panel():
    rt,da=archive_series(BASE/'output/rt15')
    result={}
    for kind,s in [('rt',rt),('da',da)]:
        # Annual operating days are Central, not UTC: retain the six UTC
        # January-1 hours that still belong to December31 in Texas.
        pieces=[before_operating_year(s,2026)]
        for year in range(2010,2021):
            d=pd.read_parquet(BASE/f'output/trading_history/{kind}_{year}_hourly.parquet')
            pieces.append(d.set_index('delivery_start_utc').price)
        current=pd.read_parquet(BASE/f'output/trading_latest/{kind}_source_prices.parquet').set_index('delivery_start_utc').price
        pieces.append(complete_hourly(current) if kind=='rt' else current)
        joined=pd.concat(pieces).sort_index()
        if not joined.index.is_unique:raise ValueError('Duplicate price hours')
        result[kind]=joined
    raw=pd.concat([result['rt'].rename('rt_price_usd_mwh'),result['da'].rename('da_actual')],axis=1).dropna()
    local=raw.index.tz_convert('America/Chicago')
    raw['delivery_date']=local.tz_localize(None).normalize();raw['hour_ending']=local.hour+1
    bad=[]
    for day,g in raw.groupby('delivery_date'):
        expected=pd.date_range(day.tz_localize('America/Chicago'),(day+pd.Timedelta(days=1)).tz_localize('America/Chicago'),freq='h',inclusive='left').tz_convert('UTC')
        if not g.index.equals(expected):bad.append(dict(delivery_date=str(day.date()),hours=len(g),expected_hours=len(expected)))
    pd.DataFrame(bad).to_csv(OUT/'excluded_incomplete_days.csv',index=False)
    raw=raw.loc[~raw.delivery_date.isin([pd.Timestamp(r['delivery_date']) for r in bad])].copy()
    f=raw.rename_axis('delivery_start_utc').reset_index()
    f['issue_at_utc']=pd.DatetimeIndex(f.delivery_date-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
    f['labels_available_at_utc']=readiness(f.delivery_date)
    x=pd.concat([pd.DataFrame(features(f,'fourier'),columns=[f'fourier_{i}' for i in range(20)]),market_features(f,result['rt'],result['da']),recent_shape(f,result['rt'],result['da'])],axis=1)
    calendar=pd.get_dummies(pd.DataFrame({'hour':pd.Categorical(f.hour_ending,categories=range(1,25)),
          'weekday':pd.Categorical(f.delivery_date.dt.dayofweek,categories=range(7)),
          'month':pd.Categorical(f.delivery_date.dt.month,categories=range(1,13))}),drop_first=True,dtype=float)
    baseline={}
    baseline['median_recent_27days']={'rt':x.market_rt_hour_27d_median.to_numpy(),
            'spread':(x.market_rt_hour_27d_median-x.market_da_hour_27d_median).to_numpy()}
    for name,window in [('median_weekday_4weeks',4),('median_weekday_full',None)]:
        pair={}
        for target,column in [('rt','rt_price_usd_mwh'),('da','da_actual')]:
            grouped=f.groupby([f.delivery_date.dt.dayofweek,f.hour_ending])[column]
            pair[target]=grouped.transform(lambda v:v.shift(1).rolling(window,min_periods=1).median() if window else v.shift(1).expanding(min_periods=1).median()).to_numpy()
        baseline[name]={'rt':pair['rt'],'spread':pair['rt']-pair['da']}
    keep=f.delivery_date.ge('2011-01-01')
    f=f.loc[keep].reset_index(drop=True);x=x.loc[keep].reset_index(drop=True);calendar=calendar.loc[keep].reset_index(drop=True)
    baseline={name:{t:v[keep.to_numpy()] for t,v in pair.items()} for name,pair in baseline.items()}
    audit_inputs(f)
    return f,x,calendar,baseline,result


def select_margins(f):
    """Earlier validation only, 1MW before sizing; no positive result => no trade."""
    choices={};scores=[]
    mean=f.groupby('delivery_date').predicted_spread.transform('mean')
    for side in ['buy','sell']:
        for threshold in THRESHOLDS:
            if side=='buy':
                active=mean>threshold+1.;limit=np.clip(f.predicted_rt-threshold-1.,-250.,50.)
                fill=active&(f.da_actual<limit);pnl=np.where(fill,f.rt_price_usd_mwh-f.da_actual-1.,0.)
            else:
                active=mean<-threshold-1.;limit=np.maximum(f.predicted_rt+threshold+1.,-50.)
                fill=active&(f.da_actual>limit);pnl=np.where(fill,f.da_actual-f.rt_price_usd_mwh-1.,0.)
            scores.append(dict(side=side,threshold=threshold,pnl=float(pnl.sum())))
        best=max([r for r in scores if r['side']==side],key=lambda r:(r['pnl'],r['threshold']))
        choices[side]=dict(threshold=best['threshold'],enabled=best['pnl']>0,validation_pnl=best['pnl'])
    return choices,scores


def two_step_state_prediction(fitted,known_index):
    """Forecast from a filtered past state without reading later observations."""
    ssm=fitted.model.ssm
    state=fitted.filtered_state[:,known_index].copy()
    for step in range(2):
        i=known_index+step
        T=ssm['transition'];T=T if T.ndim==2 else T[:,:,min(i,T.shape[2]-1)]
        c=ssm['state_intercept'];c=c if c.ndim==1 else c[:,min(i,c.shape[1]-1)]
        state=T@state+c
    Z=ssm['design'];Z=Z if Z.ndim==2 else Z[:,:,min(known_index+2,Z.shape[2]-1)]
    d=ssm['obs_intercept'];d=d if d.ndim==1 else d[:,min(known_index+2,d.shape[1]-1)]
    return float((Z@state+d).ravel()[0])


def cached_neural(design,dates,tr,y,kind,path):
    if not (path.exists() and path.with_suffix('.joblib').exists()):return fit_neural(design,y,dates,tr,kind,path)
    from .trading_model_expansion import SequenceModel
    from .price_models import panel
    meta=joblib.load(path.with_suffix('.joblib'))
    z=meta['scaler'].transform(meta['imputer'].transform(design[meta['features']])).clip(-10,10)
    values,valid=panel(z,dates);network=SequenceModel(z.shape[1],kind)
    with np.load(path) as w:network.load_state_dict({k:torch.tensor(w[k]) for k in w.files})
    network.eval();torch.set_num_threads(1)
    with torch.no_grad():pred=network(torch.tensor(values))[torch.tensor(valid)].numpy()
    return pred*meta['target_scale']+meta['target_mean']


def ar_forecasts(history,f,training,order):
    """Use filtered state through D-2, then two exact state transitions to D."""
    hist=history.set_index('delivery_date').sort_index()
    start=f.loc[training,'delivery_date'].min();end=f.delivery_date.max()
    grid=pd.date_range(start,end,freq='D')
    first_ready=f.loc[training,'delivery_date'].max()
    answer={}
    for target,col in [('rt','rt_total'),('spread','rt_minus_da_block')]:
        y=hist[col].reindex(grid)/16.
        fit=ARIMA(y.loc[:first_ready],order=order,trend='c').fit()
        filt=ARIMA(y,order=order,trend='c').filter(fit.params)
        # State space parameters are time-invariant in these specifications.
        rows=[]
        for day in f.delivery_date.unique():
            previous=pd.Timestamp(day)-pd.Timedelta(days=2);ix=grid.get_indexer([previous])[0]
            if ix<0:rows.append(np.nan);continue
            rows.append(two_step_state_prediction(filt,ix))
        mapping=dict(zip(f.delivery_date.unique(),rows));answer[target]=f.delivery_date.map(mapping).to_numpy()
        joblib.dump(dict(params=fit.params,order=order,training_end=str(first_ready),horizon='two days from filtered D-2 state'),OUT/f'current_ar_{target}.joblib')
    return answer


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    f,x,calendar,baselines,prices=build_panel()
    history=history_from_prices(prices['rt'],prices['da']);history.to_csv(OUT/'risk_history.csv',index=False)
    f.to_parquet(OUT/'price_panel.parquet',index=False);x.to_parquet(OUT/'features.parquet',index=False)
    forecast_parts={name:[] for name in MODELS};folds=[];choices=[];selection=[]
    for year in range(2013,2027):
        train,val,test=fold_masks(f,year)
        subset=train|val|test
        g=f.loc[subset].reset_index(drop=True);design=x.loc[subset].reset_index(drop=True);cal=calendar.loc[subset].reset_index(drop=True)
        tr=train.loc[subset].reset_index(drop=True);va=val.loc[subset].reset_index(drop=True);te=test.loc[subset].reset_index(drop=True)
        fold=OUT/f'models/{year}';fold.mkdir(parents=True,exist_ok=True)
        record=dict(test_year=year,training_start=str(g.loc[tr,'delivery_date'].min().date()),training_end=str(g.loc[tr,'delivery_date'].max().date()),
            validation_start=str(g.loc[va,'delivery_date'].min().date()),validation_end=str(g.loc[va,'delivery_date'].max().date()),
            test_start=str(g.loc[te,'delivery_date'].min().date()),test_end=str(g.loc[te,'delivery_date'].max().date()),
            latest_training_label_ready=str(g.loc[tr,'labels_available_at_utc'].max()),first_validation_issue=str(g.loc[va,'issue_at_utc'].min()),
            latest_validation_label_ready=str(g.loc[va,'labels_available_at_utc'].max()),first_test_issue=str(g.loc[te,'issue_at_utc'].min()))
        folds.append(record);pd.DataFrame(folds).to_csv(OUT/'fold_audit.csv',index=False)
        y={'rt':g.rt_price_usd_mwh,'spread':g.rt_price_usd_mwh-g.da_actual}
        known={name:{t:arr[subset.to_numpy()] for t,arr in pair.items()} for name,pair in baselines.items()}
        candidates={
          'ols_calendar':(cal,LinearRegression()),'ols_fourier':(design.filter(like='fourier_'),LinearRegression()),
          'ols_dynamic':(design,LinearRegression()),'ridge':(design,Ridge(alpha=100.)),
          'elastic_net':(design,ElasticNet(alpha=.25,l1_ratio=.5,max_iter=10000)),
          'random_forest':(design,RandomForestRegressor(n_estimators=150,min_samples_leaf=40,max_features=.8,n_jobs=4,random_state=17)),
          'lightgbm':(design,LGBMRegressor(n_estimators=200,num_leaves=11,min_child_samples=100,learning_rate=.035,reg_lambda=20,n_jobs=1,verbosity=-1,random_state=17)),
          'xgboost':(design,XGBRegressor(n_estimators=200,max_depth=3,min_child_weight=50,learning_rate=.035,reg_lambda=20,n_jobs=1,random_state=17)),
        }
        for name,(dx,estimator) in candidates.items():
            known[name]={}
            for target,yy in y.items():
                saved=fold/f'{name}_{target}.joblib'
                if saved.exists():model=joblib.load(saved)['model']
                else:
                    model=make_pipeline(SimpleImputer(add_indicator=True),StandardScaler(),clone(estimator))
                    model.fit(dx.loc[tr],yy.loc[tr])
                    joblib.dump(dict(model=model,features=list(dx),fold=record),saved)
                known[name][target]=model.predict(dx)
            print('Fitted',year,name,flush=True)
        for name in ['ann','rnn','lstm']:
            known[name]={t:cached_neural(design,g.delivery_date,tr,yy,name,fold/f'{name}_{t}.npz') for t,yy in y.items()}
            print('Fitted',year,name,flush=True)
        for order,name in [((1,0,0),'ar1'),((1,0,1),'arma11')]:
            known[name]=ar_forecasts(history,g,tr,order)
            for target in ['rt','spread']:shutil.move(OUT/f'current_ar_{target}.joblib',fold/f'{name}_{target}.joblib')
        for name,pair in known.items():
            ids=g[['delivery_date','delivery_start_utc','issue_at_utc','hour_ending','rt_price_usd_mwh','da_actual']].copy()
            ids['predicted_rt']=pair['rt'];ids['predicted_spread']=pair['spread']
            valid=ids.loc[va&g.hour_ending.between(7,22)].copy();testing=ids.loc[te&g.hour_ending.between(7,22)].copy()
            if valid[['predicted_rt','predicted_spread']].isna().any().any() or testing[['predicted_rt','predicted_spread']].isna().any().any():raise ValueError('Missing model forecast '+name)
            margins,scores=select_margins(valid)
            for row in scores:selection.append(dict(test_year=year,model=name,**row))
            choices.append(dict(test_year=year,model=name,**margins))
            testing['test_year']=year;forecast_parts[name].append(testing)
        pd.DataFrame(selection).to_csv(OUT/'validation_threshold_scores.csv',index=False)
        (OUT/'thresholds.json').write_text(json.dumps(choices,indent=2)+'\n')
        for name,parts in forecast_parts.items():pd.concat(parts,ignore_index=True).to_parquet(OUT/f'{name}_predictions.parquet',index=False)
        print('Completed forecast fold',year,flush=True)
    replay(history,choices)


def replay(history=None,choices=None):
    if history is None:history=pd.read_csv(OUT/'risk_history.csv',parse_dates=['delivery_date','available_at_utc'])
    if choices is None:choices=json.loads((OUT/'thresholds.json').read_text())
    from .trading_quote_account import account_replay
    metrics_rows=[]
    for name in MODELS:
        parts=[];forecasts=pd.read_parquet(OUT/f'{name}_predictions.parquet')
        for year,g in forecasts.groupby('test_year'):
            chosen=next(r for r in choices if r['model']==name and r['test_year']==year)
            candidates={}
            for side in ['buy','sell']:
                o,_=auction_replay(g,chosen[side]['threshold'],side=side,capital=5000000.)
                if not chosen[side]['enabled']:o[['order_mw','filled_mw']]=0.
                candidates[side]=o
            parts.append(combine_orders(candidates['buy'],candidates['sell']))
        orders=pd.concat(parts,ignore_index=True)
        for cost in [0.,.25,.5,1.,2.,5.]:
            o,d=account_replay(orders,cost=cost,capital=10000000.,stress_high=9000.,granularity=1.)
            if cost==1.:
                o.to_parquet(OUT/f'{name}_orders.parquet',index=False);d.to_csv(OUT/f'{name}_daily.csv',index=False)
            for year,z in [(0,d),*list(d.groupby(d.delivery_date.dt.year))]:
                hour=o if year==0 else o.loc[o.delivery_date.dt.year.eq(year)]
                metrics_rows.append(dict(model=name,year=int(year),cost=cost,**metrics(z),**{k:v for k,v in hit_statistics(z,hour).items() if k!='net_pnl'},**daily_sharpe(z,capital=10000000.)))
        pd.DataFrame(metrics_rows).to_csv(OUT/'metrics.csv',index=False)
        print('Replayed chronological account',name,flush=True)
    write_report()


def write_report():
    from .trading_full_report import REPORT,table,money
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest=REPORT/'walkforward';dest.mkdir(exist_ok=True)
    m=pd.read_csv(OUT/'metrics.csv');m.to_csv(dest/'metrics.csv',index=False)
    for name in ['fold_audit.csv','thresholds.json','validation_threshold_scores.csv','excluded_incomplete_days.csv']:
        shutil.copyfile(OUT/name,dest/name)
    daily={name:pd.read_csv(OUT/f'{name}_daily.csv',parse_dates=['delivery_date']) for name in MODELS}
    for name,d in daily.items():d.to_csv(dest/f'{name}_daily.csv',index=False)
    original=pd.read_csv(BASE/'output/trading_two_sided/two_sided_metrics.csv')
    old=original.loc[original.policy.eq('constant_1mw')&original.cost.eq(1)].pivot(index='model',columns='year',values='net_pnl')
    old['sum_2025_2026']=old[2025]+old[2026];old['beats_median_both_years']=(old[[2025,2026]]>old.loc['recent',[2025,2026]]).all(axis=1)
    old.to_csv(dest/'original_2025_2026_comparison.csv')
    annual=m.loc[m.cost.eq(1)&m.year.ne(0)].pivot(index='model',columns='year',values='net_pnl')
    consistency=[];monthly=[];bootstrap=[]
    ref=daily['median_recent_27days'].set_index('delivery_date').net_pnl
    for name,d in daily.items():
        values=annual.loc[name];excess=values-annual.loc['median_recent_27days']
        consistency.append(dict(model=name,years=len(values),profitable_years=int(values.gt(0).sum()),years_beating_recent_median=int(excess.gt(1e-8).sum()),
            every_year_beats_median=bool(excess.gt(1e-8).all()),worst_annual_excess=float(excess.min()),total_pnl=float(values.sum()),total_excess=float(excess.sum()),
            net_2025=float(values[2025]),net_2026=float(values[2026]),beats_median_2025_and_2026=bool((excess.loc[[2025,2026]]>0).all())))
        dd=d.set_index('delivery_date').net_pnl
        for month,z in dd.groupby(dd.index.to_period('M')):
            other=ref.reindex(z.index);monthly.append(dict(model=name,month=str(month),net_pnl=float(z.sum()),median_net_pnl=float(other.sum()),excess_pnl=float((z-other).sum())))
        diff=(dd-ref.reindex(dd.index)).to_numpy();rng=np.random.default_rng(17)
        totals=[]
        for _ in range(1000):
            starts=rng.integers(len(diff),size=int(np.ceil(len(diff)/7)))
            ix=((starts[:,None]+np.arange(7))%len(diff)).ravel()[:len(diff)]
            totals.append(diff[ix].sum())
        bootstrap.append(dict(model=name,excess_total=float(diff.sum()),bootstrap_95_low=float(np.quantile(totals,.025)),bootstrap_95_high=float(np.quantile(totals,.975)),scope='Exploratory paired circular 7-observation-day blocks; no multiple-testing adjustment'))
    cons=pd.DataFrame(consistency).sort_values(['years_beating_recent_median','worst_annual_excess','total_excess'],ascending=False)
    cons.to_csv(OUT/'consistency.csv',index=False);cons.to_csv(dest/'consistency.csv',index=False)
    pd.DataFrame(monthly).to_csv(dest/'monthly_comparisons.csv',index=False);pd.DataFrame(bootstrap).to_csv(dest/'paired_bootstrap.csv',index=False)
    annual.to_csv(dest/'annual_pnl.csv')
    for label in ['median_recent_27days',*cons.loc[cons.model.ne('median_recent_27days'),'model'].head(4).tolist()]:
        d=daily[label];plt.plot(d.delivery_date,d.net_pnl.cumsum(),label=label)
    plt.title('Annual walk-forward auction simulation: 2013–2026');plt.xlabel('Delivery date');plt.ylabel('Cumulative net P&L (USD), $1/MWh cost');plt.legend(fontsize=8);plt.grid(alpha=.2);plt.tight_layout();plt.savefig(dest/'cumulative.png',dpi=160);plt.close()
    rows=[[r.model,str(r.profitable_years)+'/'+str(r.years),str(r.years_beating_recent_median)+'/'+str(r.years),money(r.total_pnl),money(r.worst_annual_excess),money(r.net_2025),money(r.net_2026)] for r in cons.itertuples()]
    oldrows=[[name,money(r[2025]),money(r[2026]),money(r['sum_2025_2026'])] for name,r in old.sort_values('sum_2025_2026',ascending=False).iterrows()]
    text='''## 24. Earlier history and annual walk-forward consistency

### 24.1 What actually won in the original 2025–2026 comparison

The existing 15 paired strategies retain their frozen 2023 price fits and 2024-selected thresholds. Their matched physical-input cohort has 333 days in 2025 and 336 in 2026. **No challenger beats the recent median in both years.** Ranking by two-year total alone conceals this change in conditions.

'''+table(['Original paired model','2025 net','2026 net','Two-year total'],oldrows)+'''
### 24.2 The new, longer test is a separate experiment

We downloaded and normalized the official 2010–2020 North Hub annual DA and quarter-hour RT archives. 2010 contains December only; 2011–2020 contain full annual grids apart from one missing RT hour in 2013. RT is averaged to hourly only when all four quarters exist. Incomplete delivery days are excluded for every model, never silently imputed as observed prices. The earlier data are joined to the existing 2021–2025 archives and the current 2026 source through December 3.

There are **14 annual test folds, 2013–2026**. Each price estimator trains on up to three years ending before its validation year. The next year selects separate buy/sell buffers; the following year tests them. For example, the 2025 fold fits 2021–2023, selects on 2024 and tests 2025; 2026 fits 2022–2024, selects on 2025 and tests 2026. Training labels are purged against the first validation issue and validation labels against the first test issue. A side is disabled if every candidate buffer has nonpositive validation profit. The exact start/end dates and cutoff audit are in [fold_audit.csv](walkforward/fold_audit.csv).

All 16 methods share calendar and admissible price history; calendar-only regressions use their declared subset. There are no realized delivery-day load/weather/generation inputs. The methods are 27-day same-hour median; last-four-comparable-weekdays median; full-history comparable-weekday/hour median; calendar OLS; Fourier OLS; dynamic OLS; ridge; elastic net; Random Forest; LightGBM; XGBoost; ANN; RNN; LSTM; daily AR(1); daily ARMA(1,1). The neural architectures and 400 training steps are fixed; scalers, imputers and target normalization fit only the fold's training sample. AR state updates end at D−2 before a D−1 09:00 issue, followed by two forecast transitions.

This is **not a retest of the old physical models before their data existed**. Price/calendar versions are fitted afresh. The new sample uses all complete price days, not the old weather-filtered cohort. Existing feature-receipt limitations remain: prices come from final/revised archives, not a completely certified tape of the exact historical first publication. RT feature lags assume the hour has ended plus one extra hour; full-day labels assume next-day 09:00 Central readiness. Calendar information is known ahead. These are disclosed timing assumptions, not proof every archived revision was known then.

The comparison requests 1MW before common account caps, uses a continuous $10m account per alternative model and integer 1MW submissions, $1/MWh variable cost, a seven-day research cash delay and a 10% drawdown stop. A **fixed $9,000/MWh positive RT stress** is used throughout this longer study to avoid carrying a $5,000 scenario backwards into older high-price regimes; it is a sizing scenario, not a certified worst-case bound or actual margin rule. This changes exposure relative to sections 20–22. Cost scenarios $0/$0.25/$0.50/$1/$2/$5 per MWh replay accounts with unchanged signals. Integer 1MW respects the minimum quoted by ERCOT notice M-A081426-01; earlier fractional-MW studies remain research scenarios. Historical results must not be compared by dollar magnitude across those distinct samples and risk assumptions.

### 24.3 Consistency against the recent median

'''+table(['Method','Profitable test years','Years beating recent median','Total net','Worst annual excess vs median','2025 net','2026 net'],rows)+'''
![Figure 7. Chronological auction P&L for the recent median and four methods ranked retrospectively by year-by-year consistency. The plotted alternatives were selected after this historical review; this is not untouched selection evidence.](walkforward/cumulative.png)

A consistency win means net P&L exceeds the same-day median after the same costs and risk rules. It does not mean each trade wins. Check [annual P&L](walkforward/annual_pnl.csv), [monthly excess](walkforward/monthly_comparisons.csv), [full metrics and cost sensitivity](walkforward/metrics.csv), and [paired block-bootstrap uncertainty](walkforward/paired_bootstrap.csv). These confidence ranges are exploratory and not adjusted for selecting among many models. More historical windows reduce dependence on one event but do not make retrospective model selection a new untouched test. No model is forced to be declared consistently superior.

All per-fold fitted estimators, feature names, validation scores, hourly forecasts, proposed/fill orders and daily account ledgers are kept under ignored `output/trading_walkforward/`. Compact daily ledgers and audits are packaged beside this report. Source archives and hashes are recorded in `output/trading_history/source_manifest.json`; [historical coverage](walkforward/historical_coverage.csv) records normalization counts. Public sources: [ERCOT historical DA](https://www.ercot.com/mp/data-products/data-product-details?id=NP4-180-ER) and [historical RT](https://www.ercot.com/mp/data-products/data-product-details?id=NP6-785-ER). Code: `code/powerforecast/trading_history_data.py` and `code/powerforecast/trading_walkforward.py`. No contract quotes, live orders or PR updates are involved.
'''
    shutil.copyfile(BASE/'output/trading_history/historical_coverage.csv',dest/'historical_coverage.csv')
    p=REPORT/'FINAL_PROJECT_REPORT.md';content=p.read_text()
    if '## 24. Earlier history' in content:
        before,tail=content.split('## 24. Earlier history',1);section,after=tail.split('## Appendix A.',1)
        later='## 25. Why a high hit ratio'+section.split('## 25. Why a high hit ratio',1)[1] if '## 25. Why a high hit ratio' in section else ''
        content=before+text+'\n\n'+later+'\n\n## Appendix A.'+after
    else:
        marker='## 25. Why a high hit ratio' if '## 25. Why a high hit ratio' in content else '## Appendix A.'
        content=content.replace(marker,text+'\n\n'+marker,1)
    p.write_text(content)
    print(cons.to_string(index=False),flush=True)

if __name__=='__main__':
    import sys
    if '--report-only' in sys.argv:write_report()
    elif '--replay-only' in sys.argv:replay()
    else:run()
