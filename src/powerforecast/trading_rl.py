"""Daily DA/RT auction environment with delayed rewards and frozen test policies.

No actions move market prices. This is a small-price-taker historical simulator.
Only publication-ready rewards and settled cash enter observations.
"""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
B=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(B/'output/rl_vendor'))
import gymnasium as gym
from gymnasium import spaces
R=B/'output/trading_physical_history';OUT=B/'output/trading_rl';OUT.mkdir(exist_ok=True)
ACTIONS=[('hold',0)]+[(side,buffer) for side in ['buy','sell'] for buffer in [0.,5.,20.,40.]]


class AuctionEnv(gym.Env):
    metadata={'render_modes':[]}
    def __init__(self,data,features,cost=1.):
        super().__init__();self.data=data;self.features=np.asarray(features,np.float32);self.cost=cost
        self.action_space=spaces.Discrete(len(ACTIONS))
        self.observation_space=spaces.Box(-100.,100.,shape=(self.features.shape[1]+6,),dtype=np.float32)
        self.reset()

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed);self.i=0;self.balance=1e7;self.peak=1e7;self.pending=[];self.labels=[];self.last_pnl=0.;self.ledger=[]
        self.now=pd.Timestamp(self.data['issues'][0]);return self._obs(),{}

    def _advance(self,clock):
        self.now=clock
        for e in [q for q in self.pending if q['cash_at']<=clock]:self.balance+=e['pnl'];self.peak=max(self.peak,self.balance)
        self.pending=[q for q in self.pending if q['cash_at']>clock]
        ready=[q for q in self.labels if q['label_at']<=clock];self.labels=[q for q in self.labels if q['label_at']>clock]
        reward=sum(q['pnl'] for q in ready)
        if ready:self.last_pnl=reward
        return reward

    def _obs(self):
        n=len(self.features);base=self.features[min(self.i,n-1)];reserve=sum(q['reserve'] for q in self.pending)
        dynamic=np.array([(self.balance-1e7)/1e6,reserve/1e6,(self.peak-self.balance)/1e6,self.last_pnl/1000,len(self.pending)/8.,float(self.i>=n)],np.float32)
        return np.clip(np.r_[base,dynamic],-100,100).astype(np.float32)

    def step(self,action):
        n=len(self.features)
        if self.i<n:
            side,buffer=ACTIONS[int(action)];day=pd.Timestamp(self.data['days'][self.i]);anchor=self.data['anchor'][self.i]
            if side=='buy':limit=np.clip(anchor-buffer-1,-250,50);order=np.ones(16);unit=np.maximum(limit+250,0)+5
            elif side=='sell':limit=np.maximum(anchor+buffer+1,-50);order=-np.ones(16);unit=np.maximum(9000-limit,0)+5
            else:limit=np.zeros(16);order=np.zeros(16);unit=np.zeros(16)
            risk=float(unit.sum());reserved=sum(q['reserve'] for q in self.pending)
            budget=min(.02*max(self.balance,0),max(.1*max(self.balance,0)-reserved,0),max(self.balance-reserved,0))
            qty=1. if side!='hold' and risk<=budget+1e-8 and self.balance>=.9*self.peak else 0.
            da=self.data['da'][self.i];rt=self.data['rt'][self.i]
            fill=qty*order*((da<limit) if side=='buy' else (da>limit) if side=='sell' else np.zeros(16,dtype=bool))
            gross=float((fill*(rt-da)).sum());volume=float(np.abs(fill).sum());pnl=gross-self.cost*volume
            cash=(day+pd.Timedelta(days=7,hours=12)).tz_localize('America/Chicago').tz_convert('UTC')
            label=(day+pd.Timedelta(days=1,hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
            if qty:
                self.pending.append(dict(cash_at=cash,reserve=risk,pnl=pnl))
                self.labels.append(dict(label_at=label,pnl=pnl))
            self.ledger.append(dict(delivery_date=day,issue_at_utc=self.now,action=int(action),side=side,buffer=buffer,
                net_pnl=pnl,gross_pnl=gross,filled_mwh=volume,submitted_mw=qty,submitted_stress=qty*risk,
                previous_reserved_stress=reserved,cash_before_order=self.balance,available_risk_budget=budget))
        self.i+=1
        clock=pd.Timestamp(self.data['issues'][self.i]) if self.i<n else pd.Timestamp(self.data['issues'][-1])+pd.Timedelta(days=self.i-n+1)
        reward=self._advance(clock)/1000.
        done=self.i>=n+8
        return self._obs(),float(reward),done,False,{'reward_clock':str(clock)}


def prepare(input_group="physical_history_weather_2021", output_dir=None):
    out=Path(output_dir) if output_dir is not None else OUT
    out.mkdir(exist_ok=True,parents=True)
    import joblib
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    f=pd.read_parquet(R/'price_panel.parquet');x=pd.read_parquet(R/f'inputs_{input_group}.parquet')
    key=json.loads((R/'model_grid_design.json').read_text())['input_version'];root=R/f'models/{key}/2025/rolling_3y/{input_group}'
    preds={}
    for target in ['rt','spread']:
        bundle=joblib.load(root/f'lightgbm_{target}.joblib');preds[target]=bundle['model'].predict(x[bundle['features']])
    # Cross-fit supervised states/anchors on the RL training rows. The final
    # 2021–23 teacher is only used on later validation/test rows.
    teacher_audit=[]
    for year in [2021,2022,2023]:
        folder=R/f'models/{key}/{year}/rolling_3y/{input_group}'
        q=pd.read_parquet(folder/'predictions.parquet',filters=[('model','==','lightgbm')]);q=q[q.split.eq('test')].set_index('delivery_start_utc')
        mask=f.delivery_date.dt.year.eq(year)
        for target,col in [('rt','predicted_rt'),('spread','predicted_spread')]:preds[target][mask.to_numpy()]=q[col].reindex(f.loc[mask,'delivery_start_utc']).to_numpy()
        audit=json.loads((folder/'audit.json').read_text());last=(pd.Timestamp(audit['train_end'])+pd.Timedelta(days=1,hours=9)).tz_localize('America/Chicago').tz_convert('UTC');first=f.loc[mask,'issue_at_utc'].min();assert last<=first
        teacher_audit.append(dict(target_year=year,last_training_label_ready=str(last),first_forecast_issue=str(first),source=str(folder)))
    (out/'training_teacher_audit.json').write_text(json.dumps(teacher_audit,indent=2)+'\n')
    source=pd.concat([f[['delivery_date','hour_ending']],x],axis=1);peak=source.loc[f.hour_ending.between(7,22)]
    features=peak.drop(columns='hour_ending').groupby('delivery_date').agg(['mean','min','max','std']);features.columns=['__'.join(v) for v in features]
    ids=f.loc[f.hour_ending.between(7,22)].copy();ids['anchor']=preds['rt'][f.hour_ending.between(7,22)];ids['supervised_spread']=preds['spread'][f.hour_ending.between(7,22)]
    market=pd.read_parquet(R/'inputs_prices_calendar.parquet')
    ids['median_anchor']=market.market_rt_hour_27d_median.loc[ids.index]
    ids['median_spread']=market.market_rt_hour_27d_median.loc[ids.index]-market.market_da_hour_27d_median.loc[ids.index];dates=features.index
    features['supervised_rt_mean']=ids.groupby('delivery_date').anchor.mean();features['supervised_spread_mean']=ids.groupby('delivery_date').supervised_spread.mean()
    issues=(dates-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
    ready=(dates+pd.Timedelta(days=1,hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
    validation_first=pd.Timestamp('2023-12-31 09:00',tz='America/Chicago').tz_convert('UTC');test_first=pd.Timestamp('2024-12-31 09:00',tz='America/Chicago').tz_convert('UTC')
    masks={'train':(dates.year>=2021)&(dates.year<=2023)&(ready<=validation_first),
           'validation':(dates.year==2024)&(ready<=test_first),'test':dates.year>=2025}
    imp=SimpleImputer(add_indicator=True,keep_empty_features=True);scaler=StandardScaler();scaler.fit(imp.fit_transform(features.loc[masks['train']]))
    z=np.clip(scaler.transform(imp.transform(features)),-10,10).astype(np.float32)
    joblib.dump(dict(imputer=imp,scaler=scaler,features=list(features),state='Daily mean/min/max/std of all admissible hourly inputs plus frozen supervised forecasts'),out/'state_preprocessing.joblib')
    panel={}
    for split,mask in masks.items():
        days=dates[mask];positions=np.flatnonzero(mask);take=ids.set_index(['delivery_date','hour_ending'])
        panel[split]=dict(days=days.to_numpy(),issues=issues[mask].to_numpy(),features=z[positions])
        for col,name in [('rt_price_usd_mwh','rt'),('da_actual','da'),('anchor','anchor'),('median_anchor','median_anchor')]:
            panel[split][name]=take[col].unstack('hour_ending').reindex(days)[list(range(7,23))].to_numpy()
        panel[split]['predicted_spread']=ids.groupby('delivery_date').supervised_spread.mean().reindex(days).to_numpy()
        panel[split]['median_spread']=ids.groupby('delivery_date').median_spread.mean().reindex(days).to_numpy()
        assert all(np.isfinite(panel[split][k]).all() for k in ['rt','da','anchor','median_anchor','features'])
    assert ready[masks['train']].max()<=issues[masks['validation']].min()
    assert ready[masks['validation']].max()<=issues[masks['test']].min()
    return panel


def run():
    import torch,joblib
    from stable_baselines3 import DQN,A2C,PPO
    from stable_baselines3.common.env_checker import check_env
    from .trading_performance import daily_sharpe
    from .trading_sizing import metrics
    torch.set_num_threads(1);panel=prepare();check_env(AuctionEnv(panel['train'],panel['train']['features']),warn=True)
    protocol=dict(target='Daily peak DA/RT auction cashflows, not a futures quote game',actions=ACTIONS,
        reward='Net delivery PnL / 1000, revealed only after delivery +1 day 09:00. Cash settles after7days12:00.',
        state='Aggregates of all saved admissible physical/weather/price/calendar features, frozen supervised forecasts, settled cash/reserves/drawdown and last published PnL',
        train='2021–2023 with label purge',selection='2024 with label purge',test='2025–Dec3,2026, already explored historical years',
        training_teacher='Out-of-training annual historical LightGBM forecasts for2021–23 RL training states/limits; never fitted teacher predictions',
        baseline='Fixed 2025 LightGBM fit (train2021–23), held frozen through2026; median inputs are past-only',
        account='10m, max1MW/hour, integer fill,2%daily/10%pending stress reserves,9000stress,10%settledcashdrawdownstop',
        selection_rule='Within each family choose seed by2024 net profit, enable only if validation profit >0. No test retuning.',
        budget='8192 training environment steps per seed, seeds17 and43, gamma.99, fixed[64,64]network',
        limitations='Declared archive availability and revisions; finite pilot, no optimized RL claim, no market impact or actual futures execution.')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');rows=[];vals=[]
    def replay(policy,split,name,median_anchor=False):
        data=panel[split].copy()
        if median_anchor:data['anchor']=data['median_anchor']
        env=AuctionEnv(data,data['features']);obs,_=env.reset();done=False
        while not done:
            a=int(policy(obs,env));obs,_,done,_,_=env.step(a)
        d=pd.DataFrame(env.ledger);d.to_csv(OUT/f'{name}_{split}_daily.csv',index=False)
        return d
    for algo,cls in [('dqn',DQN),('a2c',A2C),('ppo',PPO)]:
        candidates=[]
        for seed in [17,43]:
            name=f'{algo}_seed{seed}';env=AuctionEnv(panel['train'],panel['train']['features'])
            kw=dict(learning_rate=3e-4,gamma=.99,policy_kwargs={'net_arch':[64,64]},seed=seed,verbose=0,device='cpu')
            if algo=='dqn':kw.update(buffer_size=20000,learning_starts=256,batch_size=64,train_freq=4,target_update_interval=500,exploration_fraction=.3)
            elif algo=='ppo':kw.update(n_steps=256,batch_size=64,n_epochs=5,ent_coef=.01)
            else:kw.update(n_steps=32,ent_coef=.01)
            if (OUT/(name+'.zip')).exists():model=cls.load(str(OUT/name),env=env,device='cpu')
            else:
                model=cls('MlpPolicy',env,**kw);model.learn(total_timesteps=8192);model.save(str(OUT/name))
            v=replay(lambda obs,e:int(model.predict(obs,deterministic=True)[0]),'validation',name)
            score=float(v.net_pnl.sum());vals.append(dict(algorithm=algo,seed=seed,validation_pnl=score));candidates.append((score,seed,name,model))
            print('Validated',name,score,flush=True)
        score,seed,name,model=max(candidates,key=lambda q:(q[0],-q[1]));enabled=score>0
        d=replay(lambda obs,e:int(model.predict(obs,deterministic=True)[0]) if enabled else 0,'test',algo)
        for year,g in [(0,d),*list(d.groupby(d.delivery_date.dt.year))]:rows.append(dict(model=algo,selected_seed=seed,enabled=enabled,year=int(year),**metrics(g),**daily_sharpe(g,capital=1e7)))
        pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False);pd.DataFrame(vals).to_csv(OUT/'validation_scores.csv',index=False)
    # Same action menu and same continuous account for a non-RL reference.
    for label in ['always_hold','always_sell_5','always_buy_5','median_rule','lightgbm_rule']:
        val=panel['validation'];scores=[];is_median=label=='median_rule'
        if label in ['median_rule','lightgbm_rule']:
            field='median_spread' if is_median else 'predicted_spread'
            for threshold in [0,5,20,40]:
                for side in ['buy','sell']:
                    def rule(obs,e,threshold=threshold,side=side):
                        i=min(e.i,len(e.features)-1);spread=val[field][i]
                        return ACTIONS.index((side,float(threshold))) if ((spread>threshold+1) if side=='buy' else (spread<-threshold-1)) else 0
                    v=replay(rule,'validation',f'{label}_{side}_{threshold}',median_anchor=is_median);scores.append((float(v.net_pnl.sum()),side,threshold))
            chosen={side:max([q for q in scores if q[1]==side],key=lambda q:(q[0],q[2])) for side in ['buy','sell']}
            def policy(obs,e):
                value=panel['test'][field][min(e.i,len(e.features)-1)]
                for side in ['buy','sell']:
                    score,_,threshold=chosen[side]
                    if score>0 and ((value>threshold+1) if side=='buy' else (value<-threshold-1)):return ACTIONS.index((side,float(threshold)))
                return 0
        else:policy=lambda obs,e:0 if label=='always_hold' else ACTIONS.index(('sell',5.)) if label=='always_sell_5' else ACTIONS.index(('buy',5.))
        d=replay(policy,'test',label,median_anchor=is_median)
        for year,g in [(0,d),*list(d.groupby(d.delivery_date.dt.year))]:rows.append(dict(model=label,selected_seed=None,enabled=True,year=int(year),**metrics(g),**daily_sharpe(g,capital=1e7)))
    pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False);print('RL pilot complete.',flush=True)


if __name__=='__main__':run()
