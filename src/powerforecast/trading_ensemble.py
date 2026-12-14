"""Chronologically selected stacked forecasts and family-agreement sizing.

Meta training uses 2024 predictions from base estimators trained on 2023;
2025/2026 labels never fit the overlay, thresholds, scalers or quantity rule.
These years were already inspected, so results remain exploratory.
"""
import json
import shutil
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from .trading_physical_2026 import BASE,OUT as PHYSICAL
from .next_day_trading import auction_replay,THRESHOLDS
from .trading_two_sided import combine_orders
from .trading_sizing import size_replay,metrics,prior_risk
from .trading_performance import daily_sharpe,capital_statistics
from .trading_jump_sizing import hit_statistics

OUT=BASE/'output/trading_ensemble'
FAMILIES={'naive':['recent'],'linear':['ridge','ols_dynamic','elastic_net'],
          'trees':['random_forest','lightgbm_planning','xgboost'],'neural':['ann','rnn','lstm']}
BASES=[name for group in FAMILIES.values() for name in group]


def attach_readiness(frame):
    f=frame.copy();f.delivery_date=pd.to_datetime(f.delivery_date)
    f.issue_at_utc=pd.to_datetime(f.issue_at_utc,utc=True)
    f.delivery_start_utc=pd.to_datetime(f.delivery_start_utc,utc=True)
    f['labels_available_at_utc']=pd.DatetimeIndex(f.delivery_date+pd.Timedelta(days=1,hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
    return f


def panels():
    original=pd.read_csv(BASE/'output/next_day_trading/hourly_forecasts.csv')
    original=attach_readiness(original);original=original.loc[original.delivery_date.dt.year.eq(2024)].copy()
    original['recent_rt']=original.recent_rt;original['recent_spread']=original.recent_spread
    expanded=pd.read_parquet(BASE/'output/trading_model_expansion/forecast_predictions.parquet')
    for name in BASES:
        if name in ['recent','ridge']:continue
        d=expanded.loc[expanded.model.eq(name),['delivery_start_utc','predicted_rt','predicted_spread']]
        d=d.rename(columns={'predicted_rt':name+'_rt','predicted_spread':name+'_spread'})
        original=original.merge(d,on='delivery_start_utc',how='left',validate='one_to_one')
    future=attach_readiness(pd.read_parquet(PHYSICAL/'all_model_predictions.parquet'))
    future=future.loc[future.hour_ending.between(7,22)].copy()
    columns=['delivery_date','delivery_start_utc','issue_at_utc','hour_ending','labels_available_at_utc','rt_price_usd_mwh','da_actual']
    predictors=[n+'_'+t for n in BASES for t in ['rt','spread']]
    training=original[columns+predictors].copy();evaluation=future[columns+predictors].copy()
    if training[predictors].isna().any().any() or evaluation[predictors].isna().any().any():raise ValueError('Missing base forecast')
    return training.reset_index(drop=True),evaluation.reset_index(drop=True),predictors


def fold_membership(frame,start,end):
    validation=frame.delivery_date.between(pd.Timestamp(start),pd.Timestamp(end))
    cutoff=frame.loc[validation,'issue_at_utc'].min()
    train=frame.labels_available_at_utc.le(cutoff)
    if not train.any() or not validation.any():raise ValueError('Empty chronological fold')
    if frame.loc[train,'labels_available_at_utc'].max()>cutoff:raise ValueError('Future meta label')
    return train,validation,cutoff


def consensus_quantities(frame,predicted_spread):
    group=pd.DataFrame({g:frame[[n+'_spread' for n in names]].mean(axis=1) for g,names in FAMILIES.items()})
    day_groups=group.groupby(frame.delivery_date).transform('mean')
    direction=pd.Series(np.asarray(predicted_spread),index=frame.index).groupby(frame.delivery_date).transform('mean')
    agreement=np.where(direction.ge(0),day_groups.gt(1.).sum(axis=1),day_groups.lt(-1.).sum(axis=1))
    # Four groups rather than ten allegedly independent models. Fixed before scoring.
    q=np.where(agreement==4,1.,np.where(agreement==3,.5,0.))
    return q,agreement


def run():
    OUT.mkdir(parents=True,exist_ok=True);train,evaluation,columns=panels()
    target=dict(rt=train.rt_price_usd_mwh,spread=train.rt_price_usd_mwh-train.da_actual)
    folds=[('2024-07-01','2024-08-31'),('2024-09-01','2024-10-31'),('2024-11-01','2024-12-31')]
    losses=[];predictions={};audit=[]
    for alpha in [1.,10.,100.]:
        v=train[['delivery_date','delivery_start_utc','issue_at_utc','hour_ending','rt_price_usd_mwh','da_actual']].copy()
        v['predicted_rt']=np.nan;v['predicted_spread']=np.nan
        errors=[]
        for start,end in folds:
            membership,holdout,cutoff=fold_membership(train,start,end)
            if alpha==1.:audit.append(dict(validation_start=start,validation_end=end,training_rows=int(membership.sum()),validation_rows=int(holdout.sum()),
                first_validation_issue=str(cutoff),latest_training_label_ready=str(train.loc[membership,'labels_available_at_utc'].max())))
            for t,y in target.items():
                model=make_pipeline(SimpleImputer(),StandardScaler(),Ridge(alpha=alpha))
                model.fit(train.loc[membership,columns],y.loc[membership]);p=model.predict(train.loc[holdout,columns])
                v.loc[holdout,'predicted_'+t]=p;errors.extend(abs(p-y.loc[holdout]).tolist())
        losses.append(dict(alpha=alpha,mean_joint_mae=float(np.mean(errors))));predictions[alpha]=v.dropna(subset=['predicted_rt','predicted_spread'])
    alpha=min(losses,key=lambda r:r['mean_joint_mae'])['alpha'];oof=predictions[alpha]
    pd.DataFrame(losses).to_csv(OUT/'meta_cv_metrics.csv',index=False);pd.DataFrame(audit).to_csv(OUT/'meta_fold_audit.csv',index=False)
    forecast={}
    for t,y in target.items():
        model=make_pipeline(SimpleImputer(),StandardScaler(),Ridge(alpha=alpha));model.fit(train[columns],y)
        forecast[t]=model.predict(evaluation[columns]);joblib.dump(dict(model=model,features=columns,alpha=alpha,training_year=2024),OUT/f'stack_{t}.joblib')
    margins={};threshold_scores=[]
    for side in ['buy','sell']:
        options=[]
        for threshold in THRESHOLDS:
            _,d=auction_replay(oof,threshold,side=side,capital=5000000.)
            options.append((float(d.net_pnl.sum()),float(threshold)))
            threshold_scores.append(dict(side=side,threshold=threshold,validation_pnl=float(d.net_pnl.sum())))
        best=max(options,key=lambda r:(r[0],r[1]));margins[side]=dict(threshold=best[1],enabled=best[0]>0)
    pd.DataFrame(threshold_scores).to_csv(OUT/'threshold_validation_metrics.csv',index=False)
    history=pd.read_csv(PHYSICAL/'market_risk_history.csv',parse_dates=['delivery_date','available_at_utc'])
    ref=json.loads((BASE/'output/trading_position_sizing/sizing_rules.json').read_text())['reference_vol_2024_median']
    cache={(pd.Timestamp(i),side):prior_risk(history,pd.Timestamp(i),side) for i in evaluation.issue_at_utc.unique() for side in ['buy','sell']}
    mean={t:pd.concat([evaluation[[n+'_'+t for n in names]].mean(axis=1) for names in FAMILIES.values()],axis=1).mean(axis=1).to_numpy() for t in ['rt','spread']}
    results=[];capitals=[];concentration=[]
    for name,pair,gate in [('family_mean',mean,False),('family_consensus',mean,True),('stacked_ridge',forecast,False),('stacked_ridge_consensus',forecast,True)]:
        f=evaluation[['delivery_date','delivery_start_utc','issue_at_utc','hour_ending','rt_price_usd_mwh','da_actual']].copy()
        f['predicted_rt']=pair['rt'];f['predicted_spread']=pair['spread']
        bmargin=margins['buy']['threshold'] if name.startswith('stacked') else 5.
        smargin=margins['sell']['threshold'] if name.startswith('stacked') else 5.
        buy,_=auction_replay(f,bmargin,side='buy',capital=5000000.);sell,_=auction_replay(f,smargin,side='sell',capital=5000000.)
        if name.startswith('stacked'):
            for side,g in [('buy',buy),('sell',sell)]:
                if not margins[side]['enabled']:g[['order_mw','filled_mw']]=0.
        orders=combine_orders(buy,sell)
        requested,votes=consensus_quantities(evaluation,pair['spread']) if gate else (np.ones(len(evaluation)),np.full(len(evaluation),np.nan))
        row=evaluation[['delivery_date','issue_at_utc']].copy();row['requested_mw']=requested;row['agreement_groups']=votes
        schedule=row.groupby('delivery_date',as_index=False).first().rename(columns={'issue_at_utc':'sizing_issue_at_utc'})
        schedule['training_labels_latest_available_at_utc']=train.labels_available_at_utc.max()
        schedule['state_available_at_utc']=schedule.sizing_issue_at_utc
        schedule.to_csv(OUT/f'{name}_sizing_schedule.csv',index=False)
        for cost in [1.,5.]:
            ledger,daily=size_replay(orders,history,name,'auto',0.,ref,cost=cost,risk_cache=cache,sizing_schedule=schedule)
            if cost==1.:
                ledger.to_parquet(OUT/f'{name}_orders.parquet',index=False);daily.to_csv(OUT/f'{name}_daily.csv',index=False)
            for year,g in daily.groupby(daily.delivery_date.dt.year):
                o=ledger.loc[pd.to_datetime(ledger.delivery_date).dt.year.eq(year)]
                results.append(dict(model=name,year=int(year),cost=cost,**metrics(g),**{k:v for k,v in hit_statistics(g,o).items() if k!='net_pnl'},**daily_sharpe(g)))
                if cost==1.:
                    capitals.append(dict(model=name,year=int(year),**capital_statistics(o,g)))
                    storm=g.delivery_date.isin(pd.to_datetime(['2026-01-25','2026-01-26']))
                    concentration.append(dict(model=name,year=int(year),net_pnl=float(g.net_pnl.sum()),storm_pnl=float(g.loc[storm,'net_pnl'].sum()),
                        net_excluding_storm=float(g.loc[~storm,'net_pnl'].sum())))
    pd.DataFrame(results).to_csv(OUT/'overlay_metrics.csv',index=False);pd.DataFrame(capitals).to_csv(OUT/'capital_metrics.csv',index=False)
    pd.DataFrame(concentration).to_csv(OUT/'concentration.csv',index=False)
    (OUT/'contract.json').write_text(json.dumps(dict(base_training='2023',meta_training='2024 base-out-of-training predictions',
        meta_cv='Three chronological 2024 validation windows with label-readiness purge',alpha=alpha,margins=margins,
        family_groups=FAMILIES,consensus_size='0MW for <3/4 family agreement; 0.5MW for 3/4; 1MW for4/4; common caps apply',
        evaluation='2025 and336 common2026 days, already inspected; exploratory, no2025/26 label fits',
        limitation='Agreement is not a calibrated probability; correlated model errors and spike concentration remain'),indent=2))
    print(pd.DataFrame(results).loc[lambda d:(d.year==2026)&(d.cost==1),['model','net_pnl','daily_hit_ratio','max_drawdown','sharpe_active_daily_annualized']].to_string(index=False))


def write_report():
    """Keep local handoff evidence beside the existing offline research paper."""
    from .trading_full_report import REPORT, table, money, aggregate_saved_sharpes
    dest=REPORT/'ensemble';dest.mkdir(exist_ok=True)
    for p in OUT.iterdir():
        if p.is_file():shutil.copyfile(p,dest/p.name)
    raw=pd.read_csv(PHYSICAL/'physical_strategy_metrics.csv')
    raw.loc[raw.year.eq(2026)&raw.cost.eq(1)&raw.policy.eq('constant_1mw')].to_csv(dest/'all_33_strategy_hit_ratios.csv',index=False)
    paired=pd.read_csv(BASE/'output/trading_two_sided/two_sided_metrics.csv')
    paired=paired.loc[paired.year.eq(2026)&paired.cost.eq(1)&paired.policy.eq('constant_1mw')]
    paired.to_csv(dest/'paired_strategy_hit_ratios.csv',index=False)
    hit_rows=[[r.model,f'{r.winning_days}/{r.traded_days}',f'{100*r.daily_hit_ratio:.1f}%',money(r.average_winning_day),money(r.average_losing_day),money(r.net_pnl)] for r in paired.itertuples()]
    results=pd.read_csv(OUT/'overlay_metrics.csv');c=pd.read_csv(OUT/'concentration.csv')
    rows=[]
    for name in ['family_mean','family_consensus','stacked_ridge','stacked_ridge_consensus']:
        a=results.loc[results.model.eq(name)&results.year.eq(2026)&results.cost.eq(1)].iloc[0]
        previous=results.loc[results.model.eq(name)&results.year.eq(2025)&results.cost.eq(1)].iloc[0]
        expensive=results.loc[results.model.eq(name)&results.year.eq(2026)&results.cost.eq(5)].iloc[0]
        rest=c.loc[c.model.eq(name)&c.year.eq(2026),'net_excluding_storm'].iloc[0]
        rows.append([name,money(previous.net_pnl),money(a.net_pnl),str(int(a.traded_days)),f'{100*a.daily_hit_ratio:.1f}%' if pd.notna(a.daily_hit_ratio) else 'Undefined',money(rest),money(expensive.net_pnl)])
    text='''## 22. Hit ratios, forecast agreement and a tested stacking overlay

### 22.1 Winning often is different from making money

A hit is a profitable **filled trading day after the assumed variable cost**. No-fill days are excluded from this denominator; zero-profit filled days are not wins. The figures below use the same 336 eligible 2026 dates, constant 1MW requests before caps, shared $5m account per alternative strategy and $1/MWh cost. These are simulated auction trades, not executed ICE futures. Hour-level hit ratios are saved separately in the CSV and must not be mixed with these day-level ratios.

'''+table(['Paired model','Winning/traded days','Day hit ratio','Average winning day','Average losing day','Net P&L'],hit_rows)+'''
The median wins on 55% of traded days yet loses money: 0.55 × $65.14 minus 0.45 × $159.16 is approximately **−$35.79 per traded day**. At that win/loss size ratio it needs about 71% wins to break even. This can occur without a coding fault: occasional losses overwhelm frequent small wins. Conversely, Random Forest wins on only 43.8% of traded days but its wins are larger. Its profit remains heavily concentrated in two January days. ARMA's 80% is only 12 wins in 15 traded days, not strong evidence from hundreds of trades.

All 33 original one-sided/control strategies, including no-trade cases, are in [the complete hit-ratio CSV](ensemble/all_33_strategy_hit_ratios.csv). The [15 paired strategies](ensemble/paired_strategy_hit_ratios.csv) retain wins, losses, hourly hits and denominators. Undefined means no trades, not zero accuracy.

### 22.2 What was actually tested

Ten base forecasts are grouped into four families: recent median; ridge/dynamic OLS/elastic net; Random Forest/planning LightGBM/XGBoost; ANN/RNN/LSTM. Giving each family equal weight avoids counting three related neural networks as three independent confirmations. It does not eliminate correlated errors.

The equal-family mean predicts each delivery hour's RT price and RT-minus-DA spread. It uses fixed $5/MWh buy/sell buffers. The agreement overlay requests 0MW below three-of-four family agreement, 0.5MW for three and 1MW for four, before existing cash and risk caps. A family agrees only if its predicted mean peak spread exceeds +$1/MWh for a buy or is below −$1/MWh for a sell. Counts are not calibrated win probabilities.

The stacked model is a regularized linear combination of the ten saved RT and ten spread predictions. The original price estimators were fitted on 2023; the overlay learns from their 2024 predictions, not their in-training fitted values. Three expanding training folds validate July–August, September–October and November–December 2024. Each fold excludes labels not ready by its first forecast issue. Ridge penalties 1, 10 and 100 are compared; 100 wins the joint RT/spread MAE comparison. Per-fold scaling and imputation are fitted only on that fold's training data. Final weights fit 2024 and are frozen for 2025/2026. Buy/sell buffers are selected using chronological validation predictions; the sell side is disabled because none of the tested sell buffers made positive validation P&L.

This is a first overlay experiment using already researched evaluation years, not a fresh untouched test or a nested-CV profitability guarantee. Label readiness uses the existing next-day-09:00-Central convention; complete original receipt certification is not supplied. Base input vintage limitations from section 16 still apply. All overlays share the same auction replay, capital caps, delayed cash assumption and cost sensitivity.

'''+table(['Overlay','2025 net','2026 net','2026 traded days','2026 hit ratio','2026 excluding Jan 25–26','2026 net at $5/MWh'],rows)+'''
**Conclusion:** the equal-family average makes $10,272.69 in 2026, but loses $732.90 excluding the two January storm days and loses money in 2025. Requiring agreement reduces 2026 profit to $3,216.45; the fitted stack loses $185.78. Combining stack and agreement produces no 2026 trades. These experiments do not establish a better strategy. The next sizing study should estimate expected gain and tail loss conditional on agreement, validate that relationship chronologically, and cap exposure; simply buying more whenever more models agree is unsupported.

### 22.3 Official ERCOT forecasts and remaining inputs

ERCOT publishes its own [seven-day system load forecasts](https://www.ercot.com/mp/data-products/data-product-details?id=NP3-565-CD), plus wind and solar forecasts. The current next-day trading models instead use **our own weather-based load, wind and solar forecasts**, historical regional patterns and publication-admitted ERCOT planning capacity. They do not yet have a matched historical panel of ERCOT's official load forecasts or battery-dispatch forecasts. Older short-horizon studies use cutoff-admitted ERCOT dispatch/outlook signals, which is a different experiment.

The [battery dashboard](https://www.ercot.com/gridmktinfo/dashboards/energystorageresources) reports actual battery operation; a last observed charging value is not tomorrow's charging forecast. The [January 2027 MORA](https://www.ercot.com/files/docs/2026/11/06/MORA_January_2027.pdf) includes a battery-output submodel for monthly peak-day scenarios. That does not supply a certified historical hourly battery forecast for every trading decision in 2023–2026. Archived, timestamped load/renewable forecasts, available reserves, outage notices and battery state-of-charge/dispatch information are useful next comparisons. Each must be admitted by the actual decision cutoff and tested one at a time.

### 22.4 More historical validation and actual contract data

More rolling windows are feasible: train on earlier years, select settings on the next period, test the following period, then advance the entire schedule. Rebuild upstream forecasts and all base-model out-of-training predictions inside each window before fitting a stack. Never shuffle dates or train a stack on a base model's fitted training predictions. Longer target history alone does not recreate archived forecast vintages. The assembled physical pipeline starts in 2023; extending every model further back needs those missing forecast vintages and new chronological fits. Market and battery-fleet changes mean older data are not automatically better. The three new folds above validate the overlay, not every historical base model.

For the relevant ICE contracts, [ERA daily peak mini](https://www.ice.com/products/71544051) lists up to 365 consecutive daily periods. [ERN monthly RT peak](https://www.ice.com/products/6590337) lists up to 50 consecutive monthly periods, about four years and two months. A different [physical OTC peak contract](https://www.ice.com/api/productguide/spec/62844615/pdf) lists up to 120 months; it is not the same cash-settled daily future. Listing horizon is product-specific, not proof of executable liquidity at the far expiry.

[Databento pricing](https://databento.com/pricing) currently lists ICE Futures US and $125 of new-user historical-data credits. Check instrument definitions and coverage for ERA/ERN in IFUS.IMPACT before spending credits; exact contract/date coverage has not been confirmed or downloaded here. Request dated-contract best bid/ask, timestamps, sizes, trades and settlements, and obtain a cost estimate first. [WRDS Datastream](https://wrds-www.wharton.upenn.edu/pages/news/wharton-research-data-services-adds-refinitiv-datastream-and-esg-data-to-its-offerings/) includes commodity/futures data, but institutional entitlements, exact symbols, historical dates and fields need checking. A WRDS login does not prove access to an intraday ICE quote tape.

Free [EIA NYMEX futures history](https://www.eia.gov/dnav/pet/PET_PRI_FUT_S1_D.htm) is an alternative energy dataset, but stops after April 5, 2024 and does not provide executable ICE ERCOT bid/ask history. ERCOT public settlement data can reconstruct a contract's final reference index; they cannot reconstruct the historical entry bid/ask. No actual-contract execution backtest is established by these sources alone. This availability review is as of December 4, 2026.

Code: `code/powerforecast/trading_ensemble.py`. Frozen stack artifacts, feature lists, fold audit, validation scores, daily cash ledgers, quantities and hourly proposed/fill orders are saved in [ensemble/contract.json](ensemble/contract.json) and sibling files. These are local research updates; nothing has been pushed to the PR.
'''
    path=REPORT/'FINAL_PROJECT_REPORT.md';content=path.read_text()
    if '## 22. Hit ratios,' in content:
        before,tail=content.split('## 22. Hit ratios,',1)
        section,after=tail.split('## Appendix A.',1)
        later='## 23. Authenticated Databento'+section.split('## 23. Authenticated Databento',1)[1] if '## 23. Authenticated Databento' in section else ''
        content=before+text+'\n\n'+later+'\n\n## Appendix A.'+after
    else:content=content.replace('## Appendix A.',text+'\n\n## Appendix A.',1)
    path.write_text(content);(REPORT/'ENSEMBLE_UPDATE.md').write_text(text)
    aggregate_saved_sharpes()


if __name__=='__main__':
    import sys
    if '--report-only' not in sys.argv:run()
    write_report()
