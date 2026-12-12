"""Explain pilot A2C event actions and its LightGBM price anchor separately."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd,joblib,torch
B=Path(__file__).resolve().parents[2];sys.path[:0]=[str(B/'code'),str(B/'code/scripts'),str(B/'output/rl_vendor')]
from powerforecast.trading_rl import prepare,OUT,R
from powerforecast.shapley import exact_group_shap,save_explanation
from explain_rl_policies import states
from stable_baselines3 import A2C


def main():
    torch.set_num_threads(1);panel=prepare();model=A2C.load(OUT/'a2c_seed43',device='cpu');prep=joblib.load(OUT/'state_preprocessing.joblib')
    tr=states(panel['train'],model);test=states(panel['test'],model)
    cols=list(prep['imputer'].get_feature_names_out(prep['features']))+['account_cash','account_reserve','account_drawdown','account_last_published_pnl','account_pending_count','account_tail']
    names=['Calendar','Price history','Physical forecasts','Physical history','Weather / supply','LightGBM forecasts','Account / recent profit']
    def cat(n):
        n=n.removeprefix('missingindicator_')
        if n.startswith('account_'):return 6
        if n.startswith('supervised_'):return 5
        if n.startswith('calendar_'):return 0
        if n.startswith('market_'):return 1
        if n.startswith('historical_'):return 3
        if n.startswith(('own_','load_mw_forecast','wind_mw_forecast','solar_mw_forecast','forecast_residual','solar_unreported')):return 2
        return 4
    groups=[[i for i,c in enumerate(cols) if cat(c)==g] for g in range(7)]
    days=pd.DatetimeIndex(panel['test']['days']);selected=pd.to_datetime(['2025-02-19','2026-01-25','2026-01-26','2026-04-24']);ix=days.get_indexer(selected);bg=np.load(OUT/'explanations/a2c_shap.npz')['background_indices']
    def predict(x):
        with torch.no_grad():p=model.policy.get_distribution(torch.as_tensor(x,dtype=torch.float32)).distribution.probs.cpu().numpy()
        return np.c_[p[:,5:].sum(axis=1)-p[:,1:5].sum(axis=1),p]
    phi,base,pred,_=exact_group_shap(predict,test[ix],tr[bg],groups);assert np.max(abs(base+phi.sum(axis=1)-pred))<1e-5
    a=pd.read_csv(OUT/'a2c_test_daily.csv',parse_dates=['delivery_date']);b=pd.read_csv(OUT/'median_rule_test_daily.csv',parse_dates=['delivery_date']);events=a.merge(b,on='delivery_date',suffixes=('_a2c','_median')).set_index('delivery_date').loc[selected].rename_axis('delivery_date').reset_index()
    f=pd.read_parquet(R/'price_panel.parquet');x=pd.read_parquet(R/'inputs_physical_history_weather_2021.parquet')
    inputs=['own_seasonal_forecast_load_mw','own_seasonal_forecast_wind_mw','own_seasonal_forecast_solar_mw','rich_weather_forecast_load_mw','rich_weather_forecast_wind_mw','rich_weather_forecast_solar_mw','rich_weather_forecast_net_load_mw','archived_temperature_DFW','archived_temperature_Houston','rich_planning_available_capacity_gw','rich_planning_supply_buffer_gw']
    for c in inputs:
        lookup=pd.DataFrame({'date':f.delivery_date,'hour':f.hour_ending,'value':x[c]}).query('7 <= hour <= 22').groupby('date').value.mean();events[c]=events.delivery_date.map(lookup)
    events['sell_minus_buy_probability']=pred[:,0]
    for k,n in enumerate(names):events['shap_'+n]=phi[:,k,0]
    # Explain probability of the chosen action too; side preference can hide buffer choices.
    for j in range(len(events)):
        action=int(events.loc[j,'action_a2c']);events.loc[j,'chosen_action_probability']=pred[j,action+1]
        for k,n in enumerate(names):events.loc[j,'chosen_action_shap_'+n]=phi[j,k,action+1]
    events.to_csv(OUT/'explanations/event_comparison.csv',index=False)
    # The price-model SHAP output has USD/MWh units, unlike action-policy SHAP.
    key=json.loads((R/'model_grid_design.json').read_text())['input_version'];bundle=joblib.load(R/f'models/{key}/2025/rolling_3y/physical_history_weather_2021/lightgbm_rt.joblib');features=bundle['features'];xx=x[features]
    train=np.flatnonzero(f.delivery_date.dt.year.between(2021,2023)&f.hour_ending.between(7,22));testix=np.flatnonzero(f.delivery_date.dt.year.ge(2025)&f.hour_ending.between(7,22));rng=np.random.default_rng(17);ci=np.sort(rng.choice(testix,96,replace=False));bi=np.sort(rng.choice(train,16,replace=False))
    labels=['Calendar','Price history','Seasonal physical forecasts','Physical history','Weather / supply'];gs=[[i for i,c in enumerate(features) if cat(c)==g] for g in range(5)]
    def price(v):return bundle['model'].predict(pd.DataFrame(v,columns=features))
    values,bb,pp,_=exact_group_shap(price,xx.iloc[ci].to_numpy(),xx.iloc[bi].to_numpy(),gs)
    med=xx.iloc[bi].median();scale=xx.iloc[bi].std().replace(0,1).fillna(1);norm=((xx.iloc[ci]-med)/scale).fillna(0).to_numpy();display=np.c_[*[norm[:,g].mean(axis=1) for g in gs]]
    save_explanation(OUT/'explanations/lightgbm_anchor','Frozen LightGBM RT anchor',labels,values[:,:,0],bb[:,0],pp[:,0],display,dict(scope='96 sampled peak hours, 2025–Dec3,2026. Frozen fit trained2021–2023.',algorithm='Exact five-group interventional Shapley,16 training-hour references',color='Mean standardized engineered features within each group',limits='Explains price anchor, not actor actions, limits or realized profit. Correlated engineered inputs are replaced by group.'))
    print('Event and LightGBM explanations saved.')

if __name__=='__main__':main()
