"""Exact seven-group interventional Shapley explanations of frozen pilot policies.

Output is action preference, not realized profit or causal price attribution.
"""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd,joblib
B=Path(__file__).resolve().parents[2];sys.path.insert(0,str(B/'code'));sys.path.insert(0,str(B/'output/rl_vendor'))
from powerforecast.trading_rl import prepare,AuctionEnv,ACTIONS,OUT
from powerforecast.shapley import exact_group_shap
import torch
from stable_baselines3 import DQN,A2C,PPO
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
D=OUT/'explanations';D.mkdir(exist_ok=True)

def states(data,model):
    env=AuctionEnv(data,data['features']);obs,_=env.reset();xs=[];done=False
    while not done:
        if env.i<len(env.features):xs.append(obs.copy())
        obs,_,done,_,_=env.step(int(model.predict(obs,deterministic=True)[0]))
    return np.array(xs)


def main():
    torch.set_num_threads(1);panel=prepare();prep=joblib.load(OUT/'state_preprocessing.joblib')
    cols=list(prep['imputer'].get_feature_names_out(prep['features']))+['account_cash','account_reserve','account_drawdown','account_last_published_pnl','account_pending_count','account_tail']
    names=['Calendar','Price history','Physical forecasts','Physical history','Weather / supply','LightGBM forecasts','Account / recent profit']
    def category(n):
        n=n.removeprefix('missingindicator_')
        if n.startswith('account_'):return 6
        if n.startswith('supervised_'):return 5
        if n.startswith('calendar_'):return 0
        if n.startswith('market_'):return 1
        if n.startswith('historical_'):return 3
        if n.startswith(('own_','load_mw_forecast','wind_mw_forecast','solar_mw_forecast','forecast_residual','solar_unreported')):return 2
        return 4
    groups=[[i for i,c in enumerate(cols) if category(c)==k] for k in range(7)]
    all_importance=[];audit=[];rng=np.random.default_rng(17)
    metrics=pd.read_csv(OUT/'metrics.csv')
    for algo,cls in [('dqn',DQN),('a2c',A2C),('ppo',PPO)]:
        seed=int(metrics.loc[metrics.model.eq(algo)&metrics.year.eq(0),'selected_seed'].iloc[0]);model=cls.load(OUT/f'{algo}_seed{seed}',device='cpu')
        tr=states(panel['train'],model);test=states(panel['test'],model)
        ix=np.sort(rng.choice(len(test),96,replace=False));bi=np.sort(rng.choice(len(tr),16,replace=False));cases=test[ix];background=tr[bi]
        def predict(x):
            with torch.no_grad():
                obs=torch.as_tensor(np.asarray(x,np.float32),device=model.device)
                if algo=='dqn':
                    q=model.q_net(obs);act=q.argmax(dim=1).cpu().numpy();direction=np.array([0 if a==0 else -1 if a<=4 else 1 for a in act]);value=q.max(dim=1).values.cpu().numpy()
                else:
                    dist=model.policy.get_distribution(obs).distribution.probs.cpu().numpy();direction=dist[:,5:].sum(axis=1)-dist[:,1:5].sum(axis=1);value=model.policy.predict_values(obs).flatten().cpu().numpy()
                return np.c_[direction,value]
        phi,base,pred,_=exact_group_shap(predict,cases,background,groups)
        error=float(np.max(np.abs(base+phi.sum(axis=1)-pred)));assert error<1e-5
        # Color denotes the within-group mean standardized state, not a physical unit.
        display=np.c_[*[cases[:,g].mean(axis=1) for g in groups]]
        np.savez_compressed(D/f'{algo}_shap.npz',values=phi,base=base,prediction=pred,display=display,case_indices=ix,background_indices=bi)
        for output in [0,1]:
            unit='greedy sell/buy direction score' if algo=='dqn' else 'sell probability minus buy probability'
            if output:unit='discounted reward estimate in $1,000 reward units'
            exp=shap.Explanation(values=phi[:,:,output],base_values=base[:,output],data=display,feature_names=names)
            ax=shap.plots.beeswarm(exp,show=False,plot_size=(10.5,5.1),s=18,alpha=.8,max_display=7)
            ax.set_xlabel('SHAP contribution to '+unit,fontsize=10);ax.set_title(algo.upper()+': '+('action preference' if output==0 else 'critic / action value'),fontsize=14,pad=14)
            ax.figure.tight_layout();ax.figure.savefig(D/f'{algo}_{"direction" if output==0 else "value"}.png',dpi=160,bbox_inches='tight');plt.close(ax.figure)
        imp=np.abs(phi[:,:,0]).mean(axis=0)
        all_importance.extend(dict(model=algo,group=n,mean_abs_shap=float(v),output='greedy direction score' if algo=='dqn' else 'sell probability minus buy probability') for n,v in zip(names,imp))
        rows=pd.DataFrame(phi[:,:,0],columns=['shap_'+n for n in names]);rows['date']=pd.to_datetime(panel['test']['days'][ix]);rows['baseline']=base[:,0];rows['preference']=pred[:,0];rows.to_csv(D/f'{algo}_direction_values.csv',index=False)
        audit.append(dict(model=algo,seed=seed,cases=96,background=16,groups=names,max_additivity_error=error,output='greedy direction score' if algo=='dqn' else 'P(sell)-P(buy)',color='Mean standardized state within group. Groups mix units.',scope='Frozen 2025–2026 pilot, not annual retrained history policies',method='Exact 2^7 group coalition enumeration with 16 training-state reference rows. Interventional replacements can form unusual correlated feature combinations; not causal.'))
        print('Explained',algo,'error',error,flush=True)
    pd.DataFrame(all_importance).to_csv(D/'global_importance.csv',index=False);(D/'method.json').write_text(json.dumps(audit,indent=2))

if __name__=='__main__':main()
