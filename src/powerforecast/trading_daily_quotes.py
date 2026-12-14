"""Forecast a daily RT peak average; quote both sides in the prior-day DA auction.

Not a futures fill simulation: hourly DA prices determine which virtual bid/offer
clears, then the corresponding hourly RT prices determine settlement payoff.
"""
from pathlib import Path
import json,shutil
import torch,joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from statsmodels.tsa.arima.model import ARIMA
from .trading_walkforward import BASE,OUT as HISTORY,MODELS,fold_masks,cached_neural,two_step_state_prediction
from .trading_quote_account import account_replay
from .trading_performance import daily_sharpe
from .trading_sizing import metrics
from .trading_jump_sizing import hit_statistics

OUT=BASE/'output/trading_daily_quotes'
WIDTHS=[1.,2.,5.,10.,20.,40.]
FAMILIES={'median':MODELS[:3],'linear':['ols_calendar','ols_fourier','ols_dynamic','ridge','elastic_net'],
          'trees':['random_forest','lightgbm','xgboost'],'neural':['ann','rnn','lstm'],'ar':['ar1','arma11']}


def extract():
    OUT.mkdir(parents=True,exist_ok=True)
    f=pd.read_parquet(HISTORY/'price_panel.parquet');x=pd.read_parquet(HISTORY/'features.parquet')
    calendar=pd.get_dummies(pd.DataFrame({'hour':pd.Categorical(f.hour_ending,categories=range(1,25)),
          'weekday':pd.Categorical(f.delivery_date.dt.dayofweek,categories=range(7)),
          'month':pd.Categorical(f.delivery_date.dt.month,categories=range(1,13))}),drop_first=True,dtype=float)
    history=pd.read_csv(HISTORY/'risk_history.csv',parse_dates=['delivery_date','available_at_utc']).set_index('delivery_date')
    records=[]
    # Recent baselines rebuilt from target histories, with only past comparable weekdays.
    base={}
    for name,window in [('median_weekday_4weeks',4),('median_weekday_full',None)]:
        base[name]=f.groupby([f.delivery_date.dt.dayofweek,f.hour_ending]).rt_price_usd_mwh.transform(lambda v:v.shift(1).rolling(window,min_periods=1).median() if window else v.shift(1).expanding(min_periods=1).median()).to_numpy()
    base['median_recent_27days']=x.market_rt_hour_27d_median.to_numpy()
    for year in range(2013,2027):
        folder=HISTORY/f'models/{year}'
        if not (folder/'arma11_spread.joblib').exists():continue
        train,val,test=fold_masks(f,year);subset=train|val|test
        g=f.loc[subset].reset_index(drop=True);design=x.loc[subset].reset_index(drop=True);cal=calendar.loc[subset].reset_index(drop=True)
        tr=train.loc[subset].reset_index(drop=True);va=val.loc[subset].reset_index(drop=True);te=test.loc[subset].reset_index(drop=True)
        for name in MODELS:
            if name in base:p=base[name][subset.to_numpy()]
            elif name in ['ann','rnn','lstm']:
                p=cached_neural(design,g.delivery_date,tr,g.rt_price_usd_mwh,name,folder/f'{name}_rt.npz')
            elif name in ['ar1','arma11']:
                saved=joblib.load(folder/f'{name}_rt.joblib');start=g.loc[tr,'delivery_date'].min();grid=pd.date_range(start,g.delivery_date.max())
                y=history.rt_total.reindex(grid)/16.
                fitted=ARIMA(y,order=saved['order'],trend='c').filter(saved['params'])
                mapping={day:two_step_state_prediction(fitted,grid.get_indexer([pd.Timestamp(day)-pd.Timedelta(days=2)])[0]) for day in g.loc[va|te,'delivery_date'].unique()}
                p=g.delivery_date.map(mapping).to_numpy()
            else:
                saved=joblib.load(folder/f'{name}_rt.joblib');dx=cal if name=='ols_calendar' else design
                p=saved['model'].predict(dx[saved['features']])
            ids=g.loc[va|te,['delivery_date','issue_at_utc','hour_ending','rt_price_usd_mwh']].copy();ids['prediction']=p[va|te]
            peak=ids.loc[ids.hour_ending.between(7,22)].groupby('delivery_date').agg(predicted_peak=('prediction','mean'),actual_peak=('rt_price_usd_mwh','mean'),issue_at_utc=('issue_at_utc','first'))
            whole=ids.groupby('delivery_date').agg(predicted_24h=('prediction','mean'),actual_24h=('rt_price_usd_mwh','mean'))
            d=peak.join(whole).reset_index();d['model']=name;d['test_year']=year;d['split']=np.where(d.delivery_date.dt.year.eq(year),'test','validation');records.append(d)
        print('Extracted daily forecasts',year,flush=True)
    result=pd.concat(records,ignore_index=True)
    combos=[]
    for (year,split),g in result.groupby(['test_year','split'],sort=False):
        for target in ['peak','24h']:
            wide=g.pivot(index='delivery_date',columns='model',values='predicted_'+target)
            family=pd.concat([wide[names].mean(axis=1).rename(fam) for fam,names in FAMILIES.items()],axis=1)
            forecasts={'combined_all_mean':wide.mean(axis=1),'combined_family_mean':family.mean(axis=1),
                       'combined_median':wide.median(axis=1),'combined_trimmed_mean':wide.apply(lambda r:np.sort(r.to_numpy())[2:-2].mean(),axis=1)}
            ids=g.drop_duplicates('delivery_date').set_index('delivery_date')
            # Meta fit uses first-half validation predictions; select quotes only on second half.
            trainmeta=(wide.index.month<=6)
            if split=='validation':
                first_later=(pd.Timestamp(year-1,7,1)-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
                ready=(wide.index+pd.Timedelta(days=1,hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
                trainmeta &= ready<=first_later
                stack=make_pipeline(StandardScaler(),Ridge(alpha=100.))
                stack.fit(wide.loc[trainmeta],ids.loc[wide.index[trainmeta],'actual_'+target])
                folder=OUT/'models';folder.mkdir(exist_ok=True)
                joblib.dump(dict(model=stack,features=list(wide),training_dates=[str(wide.index[trainmeta].min()),str(wide.index[trainmeta].max())]),folder/f'{year}_{target}_stack.joblib')
            else:stack=joblib.load(OUT/f'models/{year}_{target}_stack.joblib')['model']
            forecasts['combined_stack']=pd.Series(stack.predict(wide),index=wide.index)
            for name,p in forecasts.items():
                d=ids[['issue_at_utc','actual_peak','actual_24h']].copy();d['prediction']=p;d['target']=target;d['model']=name;d['test_year']=year;d['split']=split;combos.append(d.reset_index())
    combined=pd.concat(combos)
    # Merge the two target columns back into the same per-model contract.
    c=combined.pivot(index=['delivery_date','issue_at_utc','actual_peak','actual_24h','model','test_year','split'],columns='target',values='prediction').reset_index().rename(columns={'peak':'predicted_peak','24h':'predicted_24h'})
    result=pd.concat([result,c],ignore_index=True);result.to_parquet(OUT/'daily_forecasts.parquet',index=False)
    return result


def quote_orders(daily,prices,width,enabled=True):
    f=prices.merge(daily[['delivery_date','issue_at_utc','predicted_peak']],on='delivery_date',validate='many_to_one')
    f['buy_limit']=np.clip(f.predicted_peak-width,-250.,50.)
    f['sell_limit']=np.maximum(f.predicted_peak+width,-50.)
    f['quote_enabled']=enabled
    # Reject crossed/collapsed quotes introduced by protective clipping.
    f.loc[f.buy_limit.ge(f.sell_limit),'quote_enabled']=False
    f.loc[f.buy_limit.ge(f.sell_limit),'sell_limit']=f.loc[f.buy_limit.ge(f.sell_limit),'buy_limit']+.01
    return f


def replay():
    daily=pd.read_parquet(OUT/'daily_forecasts.parquet');raw=pd.read_parquet(HISTORY/'price_panel.parquet')
    raw=raw.loc[raw.hour_ending.between(7,22),['delivery_date','delivery_start_utc','hour_ending','rt_price_usd_mwh','da_actual']]
    choices=[];selected=[];accuracy=[]
    for (name,year),g in daily.groupby(['model','test_year']):
        val=g.loc[g.split.eq('validation')]
        if name=='combined_stack':val=val.loc[val.delivery_date.dt.month.ge(7)]
        options=[]
        for width in WIDTHS:
            o=quote_orders(val,raw,width);_,d=account_replay(o,symmetric=True,cost=1.)
            options.append((float(d.net_pnl.sum()),width))
        score,width=max(options,key=lambda r:(r[0],r[1]));enabled=score>0
        choices.append(dict(model=name,test_year=int(year),width=width,enabled=enabled,validation_pnl=score))
        test=g.loc[g.split.eq('test')]
        selected.append(quote_orders(test,raw,width,enabled).assign(model=name,test_year=year))
        for target in ['peak','24h']:
            err=test['predicted_'+target]-test['actual_'+target]
            accuracy.append(dict(model=name,year=int(year),target=target,days=len(test),mae=float(err.abs().mean()),rmse=float(np.sqrt((err**2).mean())),bias=float(err.mean())))
    pd.DataFrame(choices).to_csv(OUT/'validation_quote_widths.csv',index=False)
    pd.DataFrame(accuracy).to_csv(OUT/'forecast_accuracy.csv',index=False)
    records=[]
    for name,orders in pd.concat(selected,ignore_index=True).groupby('model'):
        for cost in [0.,1.]:
            o,d=account_replay(orders,symmetric=True,cost=cost)
            if cost==1.:
                o.to_parquet(OUT/f'{name}_orders.parquet',index=False);d.to_csv(OUT/f'{name}_daily.csv',index=False)
            for year,g in d.groupby(d.delivery_date.dt.year):
                h=o.loc[o.delivery_date.dt.year.eq(year)]
                records.append(dict(model=name,year=int(year),cost=cost,**metrics(g),**{k:v for k,v in hit_statistics(g,h).items() if k!='net_pnl'},**daily_sharpe(g,capital=10000000.)))
        print('Two-sided daily quote replayed',name,flush=True)
    pd.DataFrame(records).to_csv(OUT/'strategy_metrics.csv',index=False)
    (OUT/'contract.json').write_text(json.dumps(dict(target='RT peak mean HE07–22; full-day mean forecast scored separately',issue='Prior-day09Central; no complete Monday mean',
       quotes='Bid=predicted peak mean−width, capped at50/floor−250; offer=predicted peak mean+width, floor−50. Submit both for each peak hour; later DA clears one side or neither.',
       payoff='Signed hourly DA/RT virtual-auction payoff; not a dated futures execution or an all-or-none daily block fill',
       selection='Prior validation year selects width1/2/5/10/20/40 atcost1; no trade if all nonpositive; stack first-half meta training, second-half quote selection',
       sizing='1MW integer,10m alternative account,9000positive stress,2%daily/10%pending,7dayresearch cashdelay,10%drawdown stop',
       costs='Report0and1 perMWh;1is scenario, not verified QSE tariff'),indent=2)+'\n')

if __name__=='__main__':
    import sys
    if '--replay-only' not in sys.argv:extract()
    replay()
