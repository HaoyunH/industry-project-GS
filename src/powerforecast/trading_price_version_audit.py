"""January corrected-price input sensitivity, with final labels for settlement.

Daily display pages retain pre-correction values but not per-row first receipt
timestamps. This is a version sensitivity, not original-report certification.
"""
import json
import torch
import joblib
import numpy as np
import pandas as pd
from .trading_physical_2026 import BASE,OUT,neural_predict
from .hourly_price_challengers import archive_series,market_features,recent_shape
from .trading_latest import complete_hourly
from .next_day_trading import auction_replay
from .trading_sizing import size_replay,metrics,prior_risk
from .trading_performance import daily_sharpe


def run():
    f=pd.read_parquet(OUT/'all_model_predictions.parquet')
    x=pd.read_parquet(OUT/'model_features.parquet').drop(columns=['delivery_start_utc','issue_at_utc'])
    rt,da=archive_series(BASE/'output/rt15')
    latest=BASE/'output/trading_latest'
    rt=pd.concat([rt.loc[rt.index.tz_convert('America/Chicago').year<2026],complete_hourly(pd.read_parquet(latest/'rt_source_prices.parquet').set_index('delivery_start_utc').price)])
    da=pd.concat([da.loc[da.index.tz_convert('America/Chicago').year<2026],pd.read_parquet(latest/'da_source_prices.parquet').set_index('delivery_start_utc').price])
    corrections=[]
    for p in (OUT/'event_sources').glob('*_version_comparison.csv'):
        d=pd.read_csv(p,parse_dates=['delivery_start_utc']).set_index('delivery_start_utc')
        prior=complete_hourly(d.original_display)
        rt.loc[prior.index]=prior
        corrections.append(dict(day=p.stem[:8],quarters=len(d),max_quarter_revision=float(abs(d.original_display-d.final_archive).max())))
    before=pd.to_datetime(f.issue_at_utc,utc=True).lt(pd.Timestamp('2026-06-02T00:00Z'))
    market=pd.concat([market_features(f,rt,da),recent_shape(f,rt,da)],axis=1)
    for col in market:x.loc[before,col]=market.loc[before,col]
    thresholds={r['model']:r['threshold'] for folder in ['next_day_trading','trading_model_expansion'] for r in json.loads((BASE/f'output/{folder}/run.json').read_text())['thresholds']}
    pairs={'recent':dict(rt=x.market_rt_hour_27d_median,spread=x.market_rt_hour_27d_median-x.market_da_hour_27d_median)}
    for name in ['random_forest','xgboost','lightgbm_calendar_price','lightgbm_planning']:
        pairs[name]={}
        for target in ['rt','spread']:
            bundle=joblib.load(BASE/f'output/trading_model_expansion/{name}_{target}.joblib')
            pairs[name][target]=bundle['model'].predict(x[bundle['features']])
    for name in ['ridge','lightgbm']:
        pairs[name]={}
        for target in ['rt','spread']:
            model=joblib.load(BASE/f'output/next_day_trading/{name}_{target}_trained_2023.joblib')
            pairs[name][target]=model.predict(x[list(model.feature_names_in_)])
    for name in ['rnn','lstm']:pairs[name]={target:neural_predict(x,f.delivery_date,name,target) for target in ['rt','spread']}
    history=pd.read_csv(OUT/'market_risk_history.csv',parse_dates=['delivery_date','available_at_utc'])
    reference=json.loads((BASE/'output/trading_position_sizing/sizing_rules.json').read_text())['reference_vol_2024_median']
    cache={(pd.Timestamp(i),'sell'):prior_risk(history,pd.Timestamp(i),'sell') for i in f.issue_at_utc.unique()}
    primary=pd.read_csv(OUT/'physical_strategy_metrics.csv')
    primary=primary.loc[primary.year.eq(2026)&primary.cost.eq(1)&primary.policy.eq('constant_1mw')].set_index('model')
    rows=[]
    for name,pair in pairs.items():
        frame=f[['delivery_date','delivery_start_utc','issue_at_utc','hour_ending','rt_price_usd_mwh','da_actual']].copy()
        frame['predicted_rt']=np.asarray(pair['rt']);frame['predicted_spread']=np.asarray(pair['spread'])
        frame=frame.loc[frame.hour_ending.between(7,22)]
        label='sell_'+name;orders,_=auction_replay(frame,thresholds[label],side='sell')
        ledger,daily=size_replay(orders,history,'constant_1mw','sell',thresholds[label],reference,risk_cache=cache)
        g=daily.loc[daily.delivery_date.dt.year.eq(2026)]
        row=dict(model=label,primary_final_input_profit=float(primary.loc[label,'net_pnl']),
            display_input_profit=float(g.net_pnl.sum()),difference=float(g.net_pnl.sum()-primary.loc[label,'net_pnl']),
            **metrics(g),**daily_sharpe(g))
        rows.append(row);daily.to_csv(OUT/f'{label}_display_input_daily.csv',index=False)
        ledger.to_parquet(OUT/f'{label}_display_input_orders.parquet',index=False)
    pd.DataFrame(rows).to_csv(OUT/'price_version_sensitivity.csv',index=False)
    (OUT/'price_version_audit.json').write_text(json.dumps(dict(affected_days=corrections,
        as_of_switch='2026-06-02T00:00Z',settlement_labels='Final revised prices throughout',
        limitations='Recovered daily display values, not original per-interval publication/receipt evidence. Full revision history for every date remains uncertified.'),indent=2))
    print(pd.DataFrame(rows)[['model','primary_final_input_profit','display_input_profit','difference']].to_string(index=False))


if __name__=='__main__':run()
