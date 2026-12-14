"""Replay all native supervised families on the RL cohort and common account."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
B=Path(__file__).resolve().parents[2];sys.path.insert(0,str(B/'code'))
from powerforecast.trading_rl_history import source,replay,score_rows,clocks,YEARS,OUT,ACTIONS,R


def main():
    _,ids,agg,key=source();records=[];choices=[]
    versions=[(m,'physical_history_weather_2021') for m in ['ols','ridge','elastic_net','random_forest','lightgbm','xgboost','ann','rnn','lstm','combined_mean','combined_median']]+[(m,'prices_calendar') for m in ['fourier_ols','ar1','arma11','median_weekday4','median_weekday_full','recent_hour_median']]
    for model,group in versions:
        panels={};rules={}
        for year in YEARS:
            root=R/f'models/{key}/{year}/rolling_3y/{group}'
            q=pd.read_parquet(root/'predictions.parquet',filters=[('model','==',model)]);q=q[q.hour_ending.between(7,22)&q.delivery_date.isin(agg.index)]
            panels[year]={}
            for split in ['validation','test']:
                z=q[q.split.eq(split)];dates=pd.DatetimeIndex(sorted(z.delivery_date.unique()));t=z.set_index(['delivery_date','hour_ending'])
                data=dict(days=dates.to_numpy(),issues=clocks(dates,-1).to_numpy(),features=np.zeros((len(dates),0)))
                for col,name in [('rt_price_usd_mwh','rt'),('da_actual','da'),('predicted_rt','anchor')]:data[name]=t[col].unstack('hour_ending').reindex(dates)[list(range(7,23))].to_numpy()
                data['predicted_spread']=z.groupby('delivery_date').predicted_spread.mean().reindex(dates).to_numpy();panels[year][split]=data
            chosen={}
            for side in ['buy','sell']:
                candidates=[]
                for threshold in [0.,5.,20.,40.]:
                    def policy(o,e):
                        v=panels[year]['validation']['predicted_spread'][min(e.i,len(e.features)-1)]
                        take=v>threshold+1 if side=='buy' else v<-threshold-1
                        return ACTIONS.index((side,threshold)) if take else 0
                    dd=replay(panels[year]['validation'],policy,OUT/f'.temporary_validation.csv');candidates.append((float(dd.net_pnl.sum()),threshold))
                chosen[side]=max(candidates,key=lambda a:(a[0],a[1]));choices.append(dict(model=model,year=year,side=side,validation_profit=chosen[side][0],threshold=chosen[side][1]))
            rules[year]=chosen
        keys=['days','issues','rt','da','anchor','predicted_spread'];data={k:np.concatenate([panels[y]['test'][k] for y in YEARS]) for k in keys};data['features']=np.zeros((len(data['days']),0));yr=pd.DatetimeIndex(data['days']).year.to_numpy()
        def policy(o,e):
            i=min(e.i,len(e.features)-1);v=data['predicted_spread'][i]
            for side in ['buy','sell']:
                score,threshold=rules[int(yr[i])][side]
                if score>0 and ((v>threshold+1) if side=='buy' else (v<-threshold-1)):return ACTIONS.index((side,threshold))
            return 0
        dd=replay(data,policy,OUT/f'supervised_{model}_daily.csv')
        for cost in [0,1]:
            d=dd.copy();d['net_pnl']=d.gross_pnl-cost*d.filled_mwh
            for year,g in [(0,d),*list(d.groupby(d.delivery_date.dt.year))]:
                opening=1e7+float(d.loc[d.delivery_date<g.delivery_date.min(),'net_pnl'].sum());row=score_rows(g,'supervised_'+model,int(year),cost=cost);row['opening_account']=opening;row['period_return']=g.net_pnl.sum()/opening;records.append(row)
        pd.DataFrame(records).to_csv(OUT/'supervised_metrics.csv',index=False);pd.DataFrame(choices).to_csv(OUT/'supervised_validation_choices.csv',index=False)
        print('Matched supervised benchmark',model,flush=True)
    (OUT/'.temporary_validation.csv').unlink(missing_ok=True)

if __name__=='__main__':main()
