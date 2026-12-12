"""Annual chronological RL folds and one continuous matched account, 2015–2026.

No hyperparameters are selected on these tests. Earlier history is a retrospective
robustness study. The original two-year pilot is preserved separately.
"""
from pathlib import Path
import json,sys,hashlib
import numpy as np,pandas as pd,joblib
from .trading_rl import AuctionEnv,ACTIONS,B,R
from .trading_performance import daily_sharpe
from .trading_sizing import metrics
OUT=B/'output/trading_rl_history';OUT.mkdir(exist_ok=True)
YEARS=list(range(2015,2027));SEEDS=[17,43];STEPS=8192


def clocks(days,offset=0,hour=9):
    return (days+pd.Timedelta(days=offset,hours=hour)).tz_localize('America/Chicago').tz_convert('UTC')


def source():
    f=pd.read_parquet(R/'price_panel.parquet');x=pd.read_parquet(R/'inputs_physical_history_weather_2021.parquet')
    peak=f.hour_ending.between(7,22);ids=f.loc[peak].copy()
    a=pd.concat([f[['delivery_date','hour_ending']],x],axis=1).loc[peak]
    a=a.drop(columns='hour_ending').groupby('delivery_date').agg(['mean','min','max','std']);a.columns=['__'.join(c) for c in a]
    complete=ids.groupby('delivery_date').size();a=a.loc[complete.eq(16)];ids=ids[ids.delivery_date.isin(a.index)]
    market=pd.read_parquet(R/'inputs_prices_calendar.parquet')
    ids['median_anchor']=market.market_rt_hour_27d_median.loc[ids.index]
    ids['median_spread']=market.market_rt_hour_27d_median.loc[ids.index]-market.market_da_hour_27d_median.loc[ids.index]
    key=json.loads((R/'model_grid_design.json').read_text())['input_version']
    return f,ids,a,key


def prepare_fold(year,src):
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    f,ids0,aggregates,key=src;folder=OUT/str(year);folder.mkdir(exist_ok=True)
    start=year-4;days=aggregates.index;mask=(days.year>=start)&(days.year<=year)
    features=aggregates.loc[mask].copy();ids=ids0[ids0.delivery_date.isin(features.index)].copy()
    forecasts=[];audit=[]
    for ty in range(start,year-1):
        root=R/f'models/{key}/{ty}/rolling_3y/physical_history_weather_2021'
        q=pd.read_parquet(root/'predictions.parquet',filters=[('model','==','lightgbm')]);q=q[q.split.eq('test')]
        forecasts.append(q)
        aa=json.loads((root/'audit.json').read_text());last=clocks(pd.DatetimeIndex([aa['train_end']]),1)[0];first=q.issue_at_utc.min();assert last<=first
        audit.append(dict(role='RL training state',target_year=ty,last_training_label_ready=str(last),first_forecast_issue=str(first)))
    root=R/f'models/{key}/{year}/rolling_3y/physical_history_weather_2021'
    q=pd.read_parquet(root/'predictions.parquet',filters=[('model','==','lightgbm')]);forecasts.append(q)
    aa=json.loads((root/'audit.json').read_text());last=clocks(pd.DatetimeIndex([aa['train_end']]),1)[0]
    assert last<=q.issue_at_utc.min();audit.append(dict(role='Frozen validation/test anchor',last_training_label_ready=str(last),first_forecast_issue=str(q.issue_at_utc.min())))
    q=pd.concat(forecasts).set_index('delivery_start_utc');assert q.index.is_unique
    for dest,col in [('anchor','predicted_rt'),('predicted_spread','predicted_spread')]:ids[dest]=q[col].reindex(ids.delivery_start_utc).to_numpy()
    features['supervised_rt_mean']=ids.groupby('delivery_date').anchor.mean();features['supervised_spread_mean']=ids.groupby('delivery_date').predicted_spread.mean()
    dates=features.index;issues=clocks(dates,-1);ready=clocks(dates,1)
    vf=clocks(pd.DatetimeIndex([f'{year-1}-01-01']),-1)[0];tf=clocks(pd.DatetimeIndex([f'{year}-01-01']),-1)[0]
    masks={'train':(dates.year<=year-2)&(ready<=vf),'validation':(dates.year==year-1)&(ready<=tf),'test':dates.year==year}
    imp=SimpleImputer(add_indicator=True,keep_empty_features=True);scaler=StandardScaler();scaler.fit(imp.fit_transform(features.loc[masks['train']]))
    z=np.clip(scaler.transform(imp.transform(features)),-10,10).astype('float32')
    panel={};take=ids.set_index(['delivery_date','hour_ending'])
    for split,m in masks.items():
        dd=dates[m];p=dict(days=dd.to_numpy(),issues=issues[m].to_numpy(),features=z[m])
        for col,name in [('rt_price_usd_mwh','rt'),('da_actual','da'),('anchor','anchor'),('median_anchor','median_anchor')]:p[name]=take[col].unstack('hour_ending').reindex(dd)[list(range(7,23))].to_numpy()
        for col in ['predicted_spread','median_spread']:p[col]=ids.groupby('delivery_date')[col].mean().reindex(dd).to_numpy()
        assert all(np.isfinite(p[k]).all() for k in ['rt','da','anchor','median_anchor','features']);panel[split]=p
    assert ready[masks['train']].max()<=issues[masks['validation']].min();assert ready[masks['validation']].max()<=issues[masks['test']].min()
    joblib.dump(dict(imputer=imp,scaler=scaler,features=list(features)),folder/'state_preprocessing.joblib')
    (folder/'timing_audit.json').write_text(json.dumps(audit,indent=2))
    (folder/'split.json').write_text(json.dumps({s:dict(first=str(pd.Timestamp(p['days'][0]).date()),last=str(pd.Timestamp(p['days'][-1]).date()),days=len(p['days'])) for s,p in panel.items()},indent=2))
    return panel


def replay(data,policy,path,median=False):
    data=data.copy()
    if median:data['anchor']=data['median_anchor']
    env=AuctionEnv(data,data['features']);obs,_=env.reset();done=False
    while not done:
        obs,_,done,_,_=env.step(int(policy(obs,env)))
    d=pd.DataFrame(env.ledger);d.to_csv(path,index=False);return d


def score_rows(d,name,year,**kw):
    return dict(model=name,year=year,**kw,**metrics(d),**daily_sharpe(d,capital=1e7))


def run():
    import torch
    from stable_baselines3 import DQN,A2C,PPO
    torch.set_num_threads(1);src=source();panels={};models={};rules={};validation=[];selections=[]
    for year in YEARS:
        folder=OUT/str(year);panel=prepare_fold(year,src);panels[year]=panel;models[year]={};rules[year]={}
        for algo,cls in [('dqn',DQN),('a2c',A2C),('ppo',PPO)]:
            candidates=[]
            for seed in SEEDS:
                path=folder/f'{algo}_seed{seed}';env=AuctionEnv(panel['train'],panel['train']['features'])
                kw=dict(learning_rate=3e-4,gamma=.99,policy_kwargs={'net_arch':[64,64]},seed=seed,verbose=0,device='cpu')
                if algo=='dqn':kw.update(buffer_size=20000,learning_starts=256,batch_size=64,train_freq=4,target_update_interval=500,exploration_fraction=.3)
                elif algo=='ppo':kw.update(n_steps=256,batch_size=64,n_epochs=5,ent_coef=.01)
                else:kw.update(n_steps=32,ent_coef=.01)
                if path.with_suffix('.zip').exists():model=cls.load(path,env=env,device='cpu')
                else:model=cls('MlpPolicy',env,**kw);model.learn(total_timesteps=STEPS);model.save(path)
                d=replay(panel['validation'],lambda o,e:int(model.predict(o,deterministic=True)[0]),folder/f'{algo}_seed{seed}_validation.csv')
                pnl=float(d.net_pnl.sum());validation.append(dict(test_year=year,algorithm=algo,seed=seed,validation_pnl=pnl));candidates.append((pnl,-seed,seed,model))
            winner=max(candidates,key=lambda t:(t[0],t[1]));models[year][algo]=(winner[3],winner[0]>0)
            selections.append(dict(year=year,algorithm=algo,selected_seed=winner[2],validation_pnl=winner[0],enabled=winner[0]>0))
        for name,field in [('lightgbm_rule','predicted_spread'),('median_rule','median_spread')]:
            chosen={}
            for side in ['buy','sell']:
                options=[]
                for threshold in [0.,5.,20.,40.]:
                    def policy(o,e):
                        value=panel['validation'][field][min(e.i,len(e.features)-1)]
                        take=value>threshold+1 if side=='buy' else value<-threshold-1
                        return ACTIONS.index((side,threshold)) if take else 0
                    d=replay(panel['validation'],policy,folder/f'{name}_{side}_{int(threshold)}_validation.csv',median=name=='median_rule')
                    options.append((float(d.net_pnl.sum()),threshold))
                chosen[side]=max(options,key=lambda a:(a[0],a[1]))
            rules[year][name]=(field,chosen)
        pd.DataFrame(validation).to_csv(OUT/'validation_scores.csv',index=False);pd.DataFrame(selections).to_csv(OUT/'selections.csv',index=False)
        print('Completed training/selection',year,flush=True)
    # A single continuous account for all years, including changing policy versions.
    keys=['days','issues','rt','da','anchor','median_anchor','predicted_spread','median_spread']
    data={k:np.concatenate([panels[y]['test'][k] for y in YEARS]) for k in keys};data['features']=np.zeros((len(data['days']),0),dtype=np.float32)
    yr=pd.DatetimeIndex(data['days']).year.to_numpy();offset={y:int(np.flatnonzero(yr==y)[0]) for y in YEARS};rows=[]
    for name in ['dqn','a2c','ppo','median_rule','lightgbm_rule','always_sell_5','always_buy_5','always_hold']:
        def policy(o,e):
            i=min(e.i,len(e.features)-1);year=int(yr[i]);j=i-offset[year]
            if name in ['dqn','a2c','ppo']:
                model,enabled=models[year][name];state=np.r_[panels[year]['test']['features'][j],o[-6:]].astype('float32')
                return int(model.predict(state,deterministic=True)[0]) if enabled else 0
            if name in rules[year]:
                field,chosen=rules[year][name];value=panels[year]['test'][field][j]
                for side in ['buy','sell']:
                    score,threshold=chosen[side]
                    if score>0 and ((value>threshold+1) if side=='buy' else (value<-threshold-1)):return ACTIONS.index((side,threshold))
                return 0
            return 0 if name=='always_hold' else ACTIONS.index(('sell',5.)) if name=='always_sell_5' else ACTIONS.index(('buy',5.))
        d=replay(data,policy,OUT/f'{name}_daily.csv',median=name=='median_rule')
        for cost in [0,1]:
            dd=d.copy();dd['net_pnl']=dd.gross_pnl-cost*dd.filled_mwh
            for year,g in [(0,dd),*list(dd.groupby(dd.delivery_date.dt.year))]:
                opening=1e7+float(dd.loc[dd.delivery_date<g.delivery_date.min(),'net_pnl'].sum());result=score_rows(g,name,int(year),cost=cost)
                result['opening_account']=opening;result['period_return']=g.net_pnl.sum()/opening;rows.append(result)
        pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False)
    protocol=dict(test_years=YEARS,training='Rolling three years Y-4..Y-2, validation Y-1, test Y. Boundary labels purged.',budget=dict(steps=STEPS,seeds=SEEDS,network=[64,64]),
      training_states='Historical annual LightGBM test forecasts, never fitted teacher outputs',validation_test_anchor='Same saved LightGBM fit trained before validation, frozen through test',
      account='One continuous 10m account from2015,1MW/hour cap, shared delayed settlement/reserve/stop rules',
      controls='Median spread and LightGBM spread rules with buy/sell buffers selected on validation only; fixed buy/sell5 and hold',
      costs='1 USD/MWh primary. Zero-cost sensitivity holds recorded trades fixed.',availability='Historical revised physical archives with declared49daylag, older weather unavailable, rich input aliases documented',
      interpretation='Retrospective extension, not fresh untouched test. Main long-history strategies have different start date and are not directly pooled with this cohort.')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2));print('Continuous RL history complete.',flush=True)


if __name__=='__main__':run()
