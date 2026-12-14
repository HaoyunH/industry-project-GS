"""Frozen buy/sell triggers sharing one account; no direction chosen after delivery."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .trading_physical_2026 import BASE,OUT as PHYSICAL
from .next_day_trading import auction_replay
from .trading_sizing import size_replay,prior_risk,metrics,POLICIES
from .trading_performance import daily_sharpe,capital_statistics
from .trading_jump_sizing import hit_statistics

OUT=BASE/'output/trading_two_sided'


def combine_orders(buy,sell):
    """Select only from submitted signals, never actual fills or resulting PnL."""
    keys=['delivery_date','delivery_start_utc','issue_at_utc']
    b=buy.sort_values(keys).reset_index(drop=True);s=sell.sort_values(keys).reset_index(drop=True)
    if not b[keys].equals(s[keys]):raise ValueError('Unmatched buy/sell decisions')
    bday=b.groupby('delivery_date').order_mw.transform(lambda q:q.ne(0).any())
    sday=s.groupby('delivery_date').order_mw.transform(lambda q:q.ne(0).any())
    if (bday&sday).any():raise ValueError('Opposite active signals on the same day')
    use_buy=bday|(~sday&b.predicted_spread.ge(0))
    f=b.copy();f.loc[~use_buy]=s.loc[~use_buy]
    f['decision_side']=np.where(use_buy,'buy','sell')
    if f.groupby('delivery_date').decision_side.nunique().gt(1).any():
        # When inactive, choose the sign of the block mean rather than individual hours.
        inactive=~(bday|sday)
        sign=b.groupby('delivery_date').predicted_spread.transform('mean').ge(0)
        use_buy=bday|(inactive&sign)
        f=b.copy();f.loc[~use_buy]=s.loc[~use_buy];f['decision_side']=np.where(use_buy,'buy','sell')
    return f


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    f=pd.read_parquet(PHYSICAL/'all_model_predictions.parquet');f=f.loc[f.hour_ending.between(7,22)].reset_index(drop=True)
    thresholds={r['model']:r['threshold'] for folder in ['next_day_trading','trading_model_expansion']
                for r in json.loads((BASE/f'output/{folder}/run.json').read_text())['thresholds']}
    history=pd.read_csv(PHYSICAL/'market_risk_history.csv',parse_dates=['delivery_date','available_at_utc'])
    ref=json.loads((BASE/'output/trading_position_sizing/sizing_rules.json').read_text())['reference_vol_2024_median']
    cache={(pd.Timestamp(i),side):prior_risk(history,pd.Timestamp(i),side) for i in f.issue_at_utc.unique() for side in ['buy','sell']}
    families=['recent','ridge','lightgbm','ols_seasonal','ols_dynamic','elastic_net','random_forest',
              'lightgbm_calendar_price','lightgbm_planning','xgboost','ann','rnn','lstm','ar1','arma11']
    results=[];concentrations=[];capitals=[]
    for name in families:
        buy_name='recent_spread' if name=='recent' else name;sell_name='sell_'+name
        target=f[['delivery_date','delivery_start_utc','issue_at_utc','hour_ending','rt_price_usd_mwh','da_actual']].copy()
        target['predicted_rt']=f[name+'_rt'];target['predicted_spread']=f[name+'_spread']
        buy,_=auction_replay(target,thresholds[buy_name],side='buy')
        sell,_=auction_replay(target,thresholds[sell_name],side='sell')
        combined=combine_orders(buy,sell)
        for policy in POLICIES:
            for cost in ([1.,5.] if policy=='constant_1mw' else [1.]):
                orders,daily=size_replay(combined,history,policy,'auto',0.,ref,cost=cost,risk_cache=cache)
                if cost==1.:
                    daily.to_csv(OUT/f'{name}_{policy}_daily.csv',index=False)
                    orders.to_parquet(OUT/f'{name}_{policy}_orders.parquet',index=False)
                for year,g in daily.groupby(daily.delivery_date.dt.year):
                    o=orders.loc[pd.to_datetime(orders.delivery_date).dt.year.eq(year)]
                    results.append(dict(model=name,year=int(year),policy=policy,cost=cost,buy_threshold=thresholds[buy_name],
                        sell_threshold=thresholds[sell_name],**metrics(g),
                        **{k:v for k,v in hit_statistics(g,o).items() if k!='net_pnl'},**daily_sharpe(g)))
                    if cost==1.:
                        capitals.append(dict(model=name,year=int(year),policy=policy,**capital_statistics(o,g)))
                        if policy=='constant_1mw':
                            top=g.nlargest(2,'net_pnl');storm=g.delivery_date.isin(pd.to_datetime(['2026-01-25','2026-01-26']))
                            concentrations.append(dict(model=name,year=int(year),net_pnl=float(g.net_pnl.sum()),
                                storm_net_pnl=float(g.loc[storm,'net_pnl'].sum()),net_excluding_storm=float(g.loc[~storm,'net_pnl'].sum()),
                                net_excluding_best_two=float(g.net_pnl.sum()-top.net_pnl.sum()),best_two_dates='; '.join(top.delivery_date.dt.strftime('%Y-%m-%d'))))
        pd.DataFrame(results).to_csv(OUT/'two_sided_metrics.csv',index=False)
        print('Replayed shared-account two-sided',name,flush=True)
    pd.DataFrame(capitals).to_csv(OUT/'capital_metrics.csv',index=False)
    pd.DataFrame(concentrations).to_csv(OUT/'two_sided_concentration.csv',index=False)
    single=pd.read_csv(PHYSICAL/'physical_strategy_metrics.csv')
    single=single.loc[single.year.eq(2026)&single.policy.eq('constant_1mw')&single.cost.eq(1)].set_index('model')
    both=pd.DataFrame(results);both=both.loc[both.year.eq(2026)&both.policy.eq('constant_1mw')&both.cost.eq(1)].set_index('model')
    comparison=[]
    for n in families:
        b=single.loc['recent_spread' if n=='recent' else n];s=single.loc['sell_'+n];c=both.loc[n]
        comparison.append(dict(model=n,buy_net_pnl=b.net_pnl,sell_net_pnl=s.net_pnl,two_sided_net_pnl=c.net_pnl,
            difference_from_separate_sum=c.net_pnl-b.net_pnl-s.net_pnl,buy_traded_days=b.traded_days,sell_traded_days=s.traded_days,
            two_sided_traded_days=c.traded_days,two_sided_hit_ratio=c.daily_hit_ratio,two_sided_sharpe=c.sharpe_active_daily_annualized,
            two_sided_hac7_sharpe=c.sharpe_hac7_annualized,two_sided_max_drawdown=c.max_drawdown))
    pd.DataFrame(comparison).to_csv(OUT/'buy_sell_both_comparison.csv',index=False)
    (OUT/'contract.json').write_text(json.dumps(dict(families=families,account='One shared $5m account per alternative model',
        timing='Previous-day09Central; frozen2023 fits and2024 buy/sell thresholds; no2026 reselection',
        direction='Predicted RT-minus-DA > buy buffer+1: buy; below -sell buffer-1: sell; otherwise no trade',
        risk='Both directions share cash, stress reserves, settlement delays and halt rules',
        not_arbitrage='Future RT price is unknown; these are risky spread forecasts, not locked-in risk-free profit'),indent=2))
    print(pd.DataFrame(comparison).to_string(index=False))


def write_report():
    import shutil
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    report=BASE/'code/reports/final_project';destination=report/'two_sided';destination.mkdir(exist_ok=True)
    for name in ['two_sided_metrics.csv','capital_metrics.csv','two_sided_concentration.csv','buy_sell_both_comparison.csv','contract.json']:
        shutil.copyfile(OUT/name,destination/name)
    daily=destination/'daily_ledgers';daily.mkdir(exist_ok=True)
    for p in OUT.glob('*_daily.csv'):shutil.copyfile(p,daily/p.name)
    for name in ['random_forest','ann','lstm','recent','lightgbm','ols_seasonal']:
        shutil.copyfile(OUT/f'{name}_constant_1mw_orders.parquet',destination/f'{name}_orders.parquet')
    comparison=pd.read_csv(OUT/'buy_sell_both_comparison.csv')
    concentration=pd.read_csv(OUT/'two_sided_concentration.csv');concentration=concentration.loc[concentration.year.eq(2026)].set_index('model')
    metrics=pd.read_csv(OUT/'two_sided_metrics.csv')
    cost5=metrics.loc[metrics.year.eq(2026)&metrics.policy.eq('constant_1mw')&metrics.cost.eq(5)].set_index('model')
    labels={'recent':'Recent median','ridge':'Ridge','lightgbm':'Physical LightGBM','ols_seasonal':'Seasonal OLS','ols_dynamic':'Dynamic OLS',
            'elastic_net':'Elastic net','random_forest':'Random Forest','lightgbm_calendar_price':'Price-only LightGBM',
            'lightgbm_planning':'LightGBM + planning','xgboost':'XGBoost','ann':'ANN','rnn':'RNN','lstm':'LSTM','ar1':'AR(1)','arma11':'ARMA(1,1)'}
    def money(v):return ('−$' if v<0 else '$')+f'{abs(v):,.2f}'
    text='''## 21. Both trade directions: buy, sell, or stay out

Buy strategies were evaluated throughout the earlier research, but reporting emphasized the stronger sell results. This update also explicitly combines both directions into **one shared account** for each of the 15 paired model families. The rule buys DA/pays DA and receives RT when predicted RT−DA exceeds the frozen buy buffer plus $1/MWh; it sells DA/receives DA and pays RT when predicted RT−DA is below minus the frozen sell buffer minus $1. Otherwise it submits no trade. This is risky spread trading, sometimes called statistical arbitrage; it is not a locked-in risk-free profit because RT is unknown at the decision.

Each model retains the separate buy/sell thresholds selected on 2024 and its 2023 fitted parameters. The comparison uses the same 336 complete 2026 dates, $1/MWh assumed cost, constant 1MW request before caps, and continuous account across 2025–2026. A day cannot have both active directions under these positive thresholds. Both directions share the $5m account, pending reserves, cash release and loss controls. Combining separate P&Ls is therefore not generally the same as this replay; capital limits and previous outcomes can change permitted quantities and trade counts. Six sizing rules and $5/MWh constant-request sensitivity are also saved.

| Model | Buy-only net | Sell-only net | Shared two-sided net | Two-sided Sharpe | Two-sided net excluding Jan 25–26 | Two-sided net at $5/MWh cost |
|---|---|---|---|---|---|---|
'''
    for r in comparison.itertuples():
        text+='| '+' | '.join([labels[r.model],money(r.buy_net_pnl),money(r.sell_net_pnl),money(r.two_sided_net_pnl),
            f'{r.two_sided_sharpe:.2f}',money(concentration.loc[r.model,'net_excluding_storm']),money(cost5.loc[r.model,'net_pnl'])])+' |\n'
    chosen=['random_forest','ann','lstm','lightgbm','ols_seasonal','recent'];d=comparison.set_index('model').loc[chosen]
    fig,ax=plt.subplots(figsize=(11,4.5));x=np.arange(len(d))
    for shift,column,label in [(-.25,'buy_net_pnl','Buy only'),(0,'sell_net_pnl','Sell only'),(.25,'two_sided_net_pnl','One-account two-sided')]:
        ax.bar(x+shift,d[column],width=.25,label=label)
    ax.set_xticks(x,[labels[n] for n in chosen],rotation=15,ha='right');ax.set(title='Same 336-day 2026 cohort; $1/MWh assumed cost',xlabel='Frozen model',ylabel='Net historical P&L (USD)');ax.axhline(0,color='black',lw=.7);ax.legend(fontsize=9);ax.grid(axis='y',alpha=.15)
    fig.tight_layout();fig.savefig(destination/'buy_sell_both.png',dpi=160);plt.close(fig)
    text+='''
![Figure 6. Buy-only, sell-only and combined shared-account strategies, with unchanged models, thresholds and common risk rules. Positive buy results are retained rather than omitted.](two_sided/buy_sell_both.png)

**Interpretation:** ANN and Random Forest have profitable buy sides in this 2026 sample, so adding buying improves their headline profit. Many other buy sides lose money. The median, seasonal OLS and AR buy rules never clear their frozen trigger/limit combinations, so their combined strategy remains sell-only. The ANN combined result turns negative under the $5/MWh cost scenario. The 2025 combined Random Forest made only $1,052.98 and ANN lost $1,228.55, versus their larger positive 2026 headlines. There is no evidence that always allowing more trades creates a reliably better model.

The January gains were actual simulated **DA-minus-RT differences on the admitted hours**, not a prediction of the exact storm or a guaranteed arbitrage. ERCOT's Winter Storm Fern review places the event in the context of DA prices exceeding RT. In the original price-only example, January 25 filled all 16 peak hours; January 26 filled only the first four, because later DA clearing prices did not exceed the submitted offer limits. The separate corrected-price input audit did not change the nine audited sell P&Ls. These facts support the mechanics of the recorded gains without establishing repeatability.

For the new two-sided Random Forest, the storm contributes $9,108.59 of $9,179.85 total profit, leaving only $71.26 over all other eligible days. Combined seasonal OLS leaves $372.62; combined ANN, LSTM, LightGBM, XGBoost and AR strategies lose money excluding those two storm days. The conclusion is to retain both directions as candidates and judge them with costs, losses and event concentration—not to declare a durable sell premium or a deployable arbitrage. These periods are already researched. No PR updates or live orders are performed by this local analysis.

Full outputs: `two_sided/buy_sell_both_comparison.csv`, `two_sided/two_sided_metrics.csv`, `two_sided/two_sided_concentration.csv` and individual shared-account daily ledgers.
'''
    p=report/'FINAL_PROJECT_REPORT.md';content=p.read_text()
    if '## 21. Both trade directions:' in content:
        before,tail=content.split('## 21. Both trade directions:',1)
        section,after=tail.split('## Appendix A.',1)
        later='## 22. Hit ratios,'+section.split('## 22. Hit ratios,',1)[1] if '## 22. Hit ratios,' in section else ''
        content=before+text+'\n\n'+later+'\n\n## Appendix A.'+after
    else:content=content.replace('## Appendix A.',text+'\n\n## Appendix A.',1)
    p.write_text(content);(report/'TWO_SIDED_UPDATE.md').write_text(text)
    print('Saved two-sided comparison and paper update',flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report-only',action='store_true');args=parser.parse_args()
    if not args.report_only:run()
    write_report()
