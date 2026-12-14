"""Whole pipeline A2C weather ablation, matched original frozen pilot protocol."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
B=Path(__file__).resolve().parents[2];sys.path.insert(0,str(B/'code'))
from powerforecast.trading_rl import prepare,AuctionEnv
from powerforecast.trading_rl_history import replay,score_rows
from stable_baselines3 import A2C
import torch
D=B/'output/trading_rl_weather_ablation';D.mkdir(exist_ok=True)

def main():
    torch.set_num_threads(1);panel=prepare('physical_seasonal_history',D);candidates=[];vals=[]
    for seed in [17,43]:
        path=D/f'a2c_seed{seed}';env=AuctionEnv(panel['train'],panel['train']['features'])
        if path.with_suffix('.zip').exists():model=A2C.load(path,env=env,device='cpu')
        else:
            model=A2C('MlpPolicy',env,learning_rate=3e-4,gamma=.99,policy_kwargs={'net_arch':[64,64]},seed=seed,verbose=0,device='cpu',n_steps=32,ent_coef=.01);model.learn(total_timesteps=8192);model.save(path)
        d=replay(panel['validation'],lambda o,e:int(model.predict(o,deterministic=True)[0]),D/f'a2c_seed{seed}_validation.csv');score=float(d.net_pnl.sum());vals.append(dict(seed=seed,validation_pnl=score));candidates.append((score,-seed,model,seed))
    score,_,model,seed=max(candidates,key=lambda z:z[:2]);d=replay(panel['test'],lambda o,e:int(model.predict(o,deterministic=True)[0]) if score>0 else 0,D/'a2c_test_daily.csv')
    rows=[score_rows(g,'a2c_without_weather',int(year),selected_seed=seed) for year,g in [(0,d),*list(d.groupby(d.delivery_date.dt.year))]]
    baseline=pd.read_csv(B/'output/trading_rl/metrics.csv');baseline=baseline[baseline.model.eq('a2c')].copy();baseline['model']='a2c_with_weather'
    pd.concat([baseline,pd.DataFrame(rows)],ignore_index=True).to_csv(D/'metrics.csv',index=False);pd.DataFrame(vals).to_csv(D/'validation_scores.csv',index=False)
    (D/'protocol.json').write_text(json.dumps(dict(train='2021–2023',validation=2024,test='2025–Dec3,2026',steps=8192,seeds=[17,43],ablation='Whole pipeline: use physical_seasonal_history inputs and LightGBM anchors in place of weather-rich inputs and anchors. Contains seasonal and49dayphysicalhistory, no archived HRRRweather or weather-derived features.',limits='Two seeds, policies retrained, anchor also changes, not a causal pure-weather estimate. No test retuning.'),indent=2));print('Weather ablation done.',flush=True)

if __name__=='__main__':main()
