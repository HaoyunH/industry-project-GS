"""Package the recovered physical backtest, capital, Sharpe and trade timeline."""
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .trading_physical_2026 import BASE,OUT
from .trading_performance import daily_sharpe

REPORT=BASE/'code/reports/final_project'
DEST=REPORT/'physical_extension'


def table(headers,rows):
    return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+''.join('| '+' | '.join(map(str,row))+' |\n' for row in rows)


def money(x):return ('−$' if x<0 else '$')+f'{abs(x):,.2f}'


def aggregate_saved_sharpes():
    records=[]
    for directory in ['trading_position_sizing','trading_jump_sizing','trading_latest','trading_physical_2026','trading_two_sided','trading_ensemble']:
        root=BASE/'output'/directory
        for p in sorted(root.glob('*_daily.csv')):
            d=pd.read_csv(p)
            if not {'delivery_date','net_pnl','filled_mwh'}.issubset(d):continue
            if d.empty:continue
            d.delivery_date=pd.to_datetime(d.delivery_date)
            for year,g in d.groupby(d.delivery_date.dt.year):
                records.append(dict(source=str(p.relative_to(BASE)),run=directory,variant=p.stem.removesuffix('_daily'),year=int(year),
                    days=len(g),traded_days=int(g.filled_mwh.gt(0).sum()),net_pnl=float(g.net_pnl.sum()),**daily_sharpe(g)))
    pd.DataFrame(records).to_csv(DEST/'all_saved_strategy_sharpes.csv',index=False)


def run():
    DEST.mkdir(parents=True,exist_ok=True)
    metrics=pd.read_csv(OUT/'physical_strategy_metrics.csv');capital=pd.read_csv(OUT/'capital_metrics.csv')
    base=metrics.loc[metrics.year.eq(2026)&metrics.cost.eq(1)&metrics.policy.eq('constant_1mw')].copy().set_index('model')
    concentration=[]
    for label in base.index:
        d=pd.read_csv(OUT/f'{label}_constant_1mw_daily.csv');d=d.loc[pd.to_datetime(d.delivery_date).dt.year.eq(2026)]
        top=d.nlargest(2,'net_pnl')
        concentration.append(dict(model=label,best_two_dates='; '.join(top.delivery_date),best_two_net=float(top.net_pnl.sum()),
            profit_excluding_best_two=float(d.net_pnl.sum()-top.net_pnl.sum())))
    concentration=pd.DataFrame(concentration);concentration.to_csv(OUT/'all_model_concentration.csv',index=False)
    summary=base.reset_index().merge(concentration,on='model').merge(capital.loc[capital.year.eq(2026)&capital.policy.eq('constant_1mw')],on=['model','policy','year'],suffixes=['','_capital'])
    summary.to_csv(DEST/'all_models_2026_summary.csv',index=False)
    for filename in ['physical_strategy_metrics.csv','capital_metrics.csv','all_model_concentration.csv','weather_collection.json',
                     'forecast_contract.json','replay_contract.json','december_capacity_source.json','december_capacity.parquet','price_version_sensitivity.csv','price_version_audit.json']:
        shutil.copyfile(OUT/filename,DEST/filename)
    for filename in ['physical_inputs_2026.parquet','model_features.parquet','all_model_predictions.parquet']:
        shutil.copyfile(OUT/filename,DEST/filename)
    models=DEST/'upstream_models';models.mkdir(exist_ok=True)
    for p in (OUT/'models').glob('*'):
        if p.is_file():shutil.copyfile(p,models/p.name)
    # Every policy's compact daily ledger is supplied; selected exact hourly orders.
    daily=DEST/'daily_ledgers';daily.mkdir(exist_ok=True)
    for p in OUT.glob('*_daily.csv'):shutil.copyfile(p,daily/p.name)
    selected=['sell_random_forest','sell_xgboost','sell_recent','sell_lightgbm','sell_lstm','sell_ols_seasonal','sell_ar1']
    for model in selected:shutil.copyfile(OUT/f'{model}_constant_1mw_orders.parquet',DEST/f'{model}_orders.parquet')
    aggregate_saved_sharpes()
    # Actual trace for the price-only model discussed before physical recovery.
    orders=pd.read_csv(BASE/'output/trading_latest/sell_lightgbm_calendar_price_constant_1mw_orders.csv')
    events=orders.loc[orders.delivery_date.isin(['2026-01-25','2026-01-26'])].copy()
    events.to_csv(DEST/'january_25_26_hourly_trade_trace.csv',index=False)
    event_rows=[]
    for day,g in events.groupby('delivery_date'):
        q=g.sized_filled_mw.abs()
        event_rows.append(dict(delivery_date=day,decision_at_utc=g.issue_at_utc.iloc[0],
            predicted_mean_peak_da_minus_rt=float(-g.predicted_spread.mean()),
            filled_hours=int(q.gt(0).sum()),filled_mwh=float(q.sum()),
            da_credit=float((q*g.da_actual).sum()),rt_obligation=float((q*g.rt_price_usd_mwh).sum()),
            assumed_cost=float(q.sum()),net_pnl=float(g.sized_net_pnl.sum())))
    event=pd.DataFrame(event_rows);event.to_csv(DEST/'january_25_26_trade_summary.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for model,label in [('sell_random_forest','Random Forest'),('sell_lightgbm','Physical LightGBM'),('sell_ols_seasonal','Seasonal OLS'),('sell_recent','Recent median')]:
        d=pd.read_csv(OUT/f'{model}_constant_1mw_daily.csv');d=d.loc[pd.to_datetime(d.delivery_date).dt.year.eq(2026)]
        axes[0].plot(pd.to_datetime(d.delivery_date),d.net_pnl.cumsum(),label=label)
    axes[0].set(title='Recovered-input 2026 strategies: 336 common days',xlabel='Delivery date',ylabel='Cumulative net P&L (USD)');axes[0].legend(fontsize=8);axes[0].tick_params(axis='x',rotation=25)
    names=['sell_ols_seasonal','sell_random_forest','sell_lightgbm','sell_ar1','sell_xgboost','sell_lstm','sell_recent']
    y=np.arange(len(names));axes[1].barh(y-.17,[base.loc[n,'sharpe_active_daily_annualized'] for n in names],height=.33,label='Simple daily annualization')
    axes[1].barh(y+.17,[base.loc[n,'sharpe_hac7_annualized'] for n in names],height=.33,label='7-day HAC adjusted')
    axes[1].set_yticks(y,[n.removeprefix('sell_').replace('_',' ') for n in names]);axes[1].invert_yaxis()
    axes[1].set(title='Research active-PnL Sharpe, $1/MWh cost',xlabel='Annualized ratio; 365-day convention',ylabel='Sell strategy');axes[1].legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.15)
    axes[0].axhline(0,color='black',lw=.6);axes[1].axvline(0,color='black',lw=.6)
    fig.tight_layout();fig.savefig(DEST/'physical_models_and_sharpe.png',dpi=160);plt.close(fig)
    rf=summary.set_index('model').loc['sell_random_forest']
    primary=summary.set_index('model')
    text='''## 16. Recovered physical inputs, all-model replay, capital and Sharpe

### 16.1 The former physical-data block has been substantially resolved

The earlier section 15 recorded a missing assembled-input panel, not proof that forecast data did not exist. We recovered original NOAA HRRR forecast weather for **336 of 337 days, January 1–December 3, 2026**, applied the saved regional load and renewable estimators, and added publication-admitted planning capacity, including the December MORA workbook. This produces **8,064 hourly physical-feature rows**. October 1 remains excluded: the required 06 UTC archived wind field was absent and the tested 12 UTC alternative was not available by the prior-morning decision. February 22 uses a declared 12 UTC fallback whose archived version passes the same cutoff checks. No future observed weather or realized generation replaces a forecast.

Component model selection also respects when training labels became available. Through early February, the saved older 2025 component fits are retained. Through-2025 renewable fits first become eligible for delivery February 6; through-2025 regional load fits first become eligible for delivery February 7. January 25–26 cannot use a model trained on annual labels published in February. Price estimators remain trained on 2023 and strategy thresholds selected on 2024; neither is reselected on 2026. Regional history and SARA/MORA object revisions remain incompletely certified, and archive object availability is not a measured desk receipt time.

We replayed **33 strategy variants × six sizing policies**, plus $5/MWh cost sensitivity for constant requests. Every model uses the same **336 eligible 2026 peak days** and the same earlier 333 comparison days in 2025. The capital/reserve state carries across the year boundary. This includes original buy/sell controls, medians, ridge, seasonal/dynamic OLS, elastic net, Random Forest, LightGBM ablations, XGBoost, ANN, RNN, LSTM, daily AR(1) and ARMA(1,1). The new common-sample median result differs slightly from the preceding 337-day price-only experiment. All scores and policies are in `physical_extension/physical_strategy_metrics.csv`; the complete constant-request table follows below.

### 16.2 What the Sharpe numbers mean

The research Sharpe uses daily net settlement P&L divided by the same $5m initial account, retains eligible zero-trade days, assumes a zero cash benchmark, and annualizes by sqrt(365), since these auction rules include weekends. Missing-source dates are excluded rather than labeled as zero-return days. This is an **active-trading-PnL ratio**, not an audited investor return after financing, cash interest, collateral remuneration and fixed access charges. Those cash-flow terms are unavailable.

The simple ratio assumes independent daily returns. We also report a seven-calendar-day Bartlett/Newey–West long-run-variance adjustment (HAC), matching real dates rather than jumping across missing observations. This is a dependence sensitivity, not a precise estimate of an entire year's autocovariance or a confidence guarantee. The concern follows [Lo's Sharpe-ratio research](https://rpc.cfainstitute.org/research/financial-analysts-journal/2002/the-statistics-of-sharpe-ratios). No-fill/no-variance strategies have undefined Sharpe, not zero or infinite skill.

'''
    names=['sell_random_forest','sell_xgboost','sell_lightgbm','sell_recent','sell_ols_seasonal','sell_lstm','sell_rnn','sell_ann','sell_ar1','sell_arma11']
    rows=[]
    for n in names:
        r=primary.loc[n];rows.append((n.removeprefix('sell_'),money(r.net_pnl),str(int(r.traded_days)),f'{r.sharpe_active_daily_annualized:.2f}',f'{r.sharpe_hac7_annualized:.2f}',money(r.profit_excluding_best_two)))
    text+=table(['2026 sell strategy','Net P&L','Traded days','Simple Sharpe','HAC-7 Sharpe','P&L excluding two best days'],rows)
    text+='''
![Figure 5. Recovered-input 2026 model comparison and research Sharpe. All strategies use the same 336 days, the common account and $1/MWh assumed costs; differences in exposure and event concentration remain.](physical_extension/physical_models_and_sharpe.png)

Random Forest's two best days are January 25 and 26; removing them leaves a loss. The simple AR models also depend on those dates. Seasonal OLS has a high 2026 research Sharpe, but lost money in 2025. A high score in this extension therefore does not establish a stable winner. Current results remain exploratory and use final/revised settlement histories for several price inputs. The source/version audit below narrows one concern without certifying all vintages.

### 16.3 Total traded capital is not the same as traded energy or notional

Each strategy is evaluated as an **alternative** using one hypothetical **$5,000,000 account**. We did not allocate $5m simultaneously to every strategy or trade any real money. Do not add the alternative accounts together and call that deployed capital.

'''
    text+=f'''For the 2026 Random Forest constant-request replay:

- Filled energy: **{rf.filled_mwh:.2f}MWh**.
- Absolute DA-side notional: **{money(rf.absolute_da_leg_notional)}**.
- Absolute RT-side notional: **{money(rf.absolute_rt_leg_notional)}**.
- Two-leg absolute turnover: **{money(rf.two_leg_absolute_turnover)}**, not cash invested.
- Highest submitted one-day stress reserve: **{money(rf.peak_submitted_daily_stress)}**.
- Highest simultaneous submitted/unsettled stress reserves: **{money(rf.peak_combined_reserved_stress)}**.
- Net P&L: **{money(rf.net_pnl)}**, or approximately **{100*rf.net_pnl/5_000_000:.3f}%** of the assumed initial account over the tested 2026 days.

'''
    text+='''An energy-only financial offer does not require paying both gross legs up front. Credit/collateral covers possible settlement losses, and obligations can change when prices are corrected. Our reserves stress all submitted hours with hypothetical −$250/$5,000 RT prices and enforce percentage budgets; these are not official ERCOT credit calculations or broker margin. The $5m assumption supports these chosen quantities/budgets; it is not an independently established minimum account requirement. Smaller quantities can change the needed risk capital. `capital_metrics.csv` reports the same distinctions for every model and sizing policy.

## 17. January 25–26: what actually generated the simulated profit?

ERCOT identifies January 24–26 as Winter Storm Fern. Its public market review says RT energy prices were generally below the DA energy curve during the event; its January operations overview connects high DA prices with winter-weather uncertainty. This supplies market context, not proof of an individual model's causal mechanism. [ERCOT market review](https://www.ercot.com/files/docs/2026/02/02/10.2-Commercial-Markets-Update.pdf), [January operations overview](https://www.ercot.com/files/docs/2026/02/18/ERCOT-Monthly-Operational-Overview-January-2026.pdf).

The price-only LightGBM discussed in section 15 did not read a storm bulletin or weather forecast. At the January 24 09:00 Central decision it could already see the current operating day's DA median $169.54/MWh and peak $414.68, versus an eligible recent RT hourly value $69.33. At the January 25 decision, the corresponding DA median/peak were $461.08/$1,537.41, versus eligible RT $182.47. These are current-day auction prices already cleared on the preceding day, not tomorrow's unknown clearing prices. Its predicted next-day mean DA−RT premiums were $102.24 and $220.63, above the unchanged $3 trigger. This explains the admitted information and rule activation; it is not a new SHAP attribution or evidence that it accurately forecast every price.

'''
    text+=table(['Delivery day','Filled hours / MWh','DA financial credit','RT obligation','Assumed cost','Net P&L'],[
        (r.delivery_date,f'{r.filled_hours} / {r.filled_mwh:.0f}',money(r.da_credit),money(r.rt_obligation),money(r.assumed_cost),money(r.net_pnl)) for r in event.itertuples()])
    text+='''
On January 25 all 16 peak hours clear. On January 26 only HE07–10 clear: later DA prices are below the model's submitted offer limits, so those hours do not fill. The largest individual January 26 profit is HE08 (07:00–08:00 Central): DA $1,773.12, hourly RT $180.8075, quantity 1MW for one hour. Net = $1,773.12 − $180.8075 − $1 = **$1,591.3125**. All 32 submitted hours, forecasts, limits and outcomes are saved in `january_25_26_hourly_trade_trace.csv`. There is no retrospective choice to buy RT only in cheap hours.

### Price-correction audit

ERCOT subsequently approved RT price corrections for January 10, 22, 24, 25 and 26, with resettlements published June 17. The original investigation concerned a SCED qualifying-facility scheduling defect. [Initial notice](https://www.ercot.com/services/comm/mkt_notices/M-A020526-01), [resettlement notice](https://www.ercot.com/services/comm/mkt_notices/M-A020526-03). We compared retained daily display values with the revised annual series. Maximum individual-quarter differences were $3.96/MWh on January 25 and $1.70 on January 26. Final revised prices remain appropriate payoff labels, but later-revised values must not be assumed to have been the original decision inputs.

We therefore reran nine sell candidates with the recovered display values substituted into historical price features before the correction decision, retaining final settlement labels. Their simulated net P&L was unchanged to floating-point precision. The large January gains are not explained by those specific revisions in this sensitivity. However, a daily display does not establish every original interval's receipt time, and this audit does not certify the complete revision history. `price_version_sensitivity.csv` and `price_version_audit.json` retain the comparison.

## 18. Trading dynamics: the January 10 → January 11 timeline

At January 10 09:00 Central, January 11 DA prices do **not yet exist**. Available information includes January 10 DA prices (cleared January 9), admitted completed RT history, forecasts for January 11, calendar and eligible planning inputs. The 09:00–09:15 January 10 RT settlement cannot be known before that interval finishes. Our prior-morning hourly model uses a conservative eligible completed-hour history, not an in-progress future quarter.

- January 10, 09:00: predict January 11 RT and RT−DA; decide whether the predicted premium clears the threshold.
- Before 10:00: submit financial DAM energy-only offers through an eligible participant/QSE. These are submitted auction offers, not a continuously traded futures tape.
- Following auction clearing, normally by 13:30: learn January 11 hourly DA prices and which hourly quantities were awarded. Our replay assumes strict better-than-limit clearing and independent hourly fills.
- January 11 delivery: each cleared hourly DA credit is offset by the financial RT energy obligation. A 1MW hourly quantity is four 0.25MWh quarter-hour obligations. There is no second manual model decision that waits for the cheap RT hours.
- Settlement and possible resettlement occur later. Published prices are not immediate spendable cash; actual credit/margin and cash calendars remain outside the simplified account.

For an arithmetic example, one awarded 1MW hour at DA $50/MWh receives $50. If its four RT quarters are $30, $35, $45 and $50, their average is $40 and the RT obligation is $40. Gross profit is $10, before costs. DA is hourly in our series; there is no separately auctioned DA price for 09:00–09:15. The RT price for that quarter is a separate eventual outcome. Time series are indexed by delivery, so a DA value labeled January 11 was determined January 10 after clearing. [ERCOT financial offers and timing](https://www.ercot.com/files/docs/2025/08/22/2025_08-Day-Ahead-Market-Operations.pdf).

## 19. How this differs from ICE futures or a quoted DART swap

ICE ERA is a cash-settled 16MWh daily RT peak future. Sell one at an executable $45/MWh: if final RT peak settlement is $35, total contractual P&L is 16×($45−$35)=$160 before costs; if $60, lose $240. The quote moves as expectations change, and a trader can close with an offsetting trade. The final index averages HE07–22 rather than one instantaneous spot price. Interim variation margin and later final settlement must be modeled separately. No physical electricity is delivered under this financial future. [ICE ERA specification](https://www.ice.com/products/71544051).

ERCOT RT history can reconstruct this final reference index. It cannot reconstruct the earlier dated contract's executable bid/ask, size, liquidity or margin cash flows. Replacing that entry quote with realized DA, yesterday's settlement or the model's own forecast would invent a trade. A historical synthetic fair-value series is a model estimate, not recovered exchange quotations.

The existing DART model can support a financial auction offer because its payoff is DA−RT for filled energy. For a quoted spread swap paying DA−RT, profit instead is **realized DA−RT minus the spread agreed at entry**, times MWh. If a dealer quotes a $6 spread and the model expects $10, expected gross edge is $4/MWh; realization at $2 loses $4/MWh. A matched pair of DA and RT swaps can create this exposure with matching location, volume and delivery terms. An outright RT future needs our separate RT-level forecast compared with its quoted entry price; a DART forecast alone does not identify whether that future is cheap or expensive.

The 15-minute forecast has yet another cutoff and possible application. It cannot supply tomorrow's complete RT curve at yesterday's auction time, and it cannot retroactively change a DA offer after the auction. Current results establish historical research signals, not executable futures profitability.

For valuation research, reconstruct the daily final index exactly from ERCOT settlement prices, then forecast that index using information available before the dated contract's last trading time. A physical expected settlement is a useful model value, not a unique arbitrage-enforced futures fair price: risk premia, hedging demand, funding and forecast uncertainty can separate it from the quote. Comparing our forecast with the realized final index evaluates forecast error; comparing it with an actual entry bid/ask evaluates a possible trade.

ERA's final payment date is the **sixth clearing-organization business day following its last trading day**, not simply the day after electricity delivery. Interim variation margin can create cash flows earlier. Expiry rules depend on weekdays, weekends and NERC holidays. In the January 11, 2026 Sunday example, the weekend rule puts last trading on the preceding business day, so a January 10 Saturday signal cannot enter that dated future. The ERCOT January 10 auction for January 11 is a separate opportunity with a different timeline. Exact exchange expiry calendars and clearing holidays are required before backtesting dated contracts.

## 20. All 33 constant-request strategy results on the matched 2026 sample

Six sizing policies and both years are available in the CSVs. The table below uses the constant-1MW-requested rule, $1/MWh cost and common constraints. Undefined Sharpe means zero variance/no trades; it is not a performance win.

'''
    rows=[]
    for r in summary.itertuples():
        fmt=lambda v:'Undefined' if not np.isfinite(v) else f'{v:.2f}'
        rows.append((r.model,money(r.net_pnl),str(r.traded_days),fmt(r.sharpe_active_daily_annualized),fmt(r.sharpe_hac7_annualized),money(r.max_drawdown)))
    text+=table(['Strategy','2026 net P&L','Traded days','Simple Sharpe','HAC-7 Sharpe','Max drawdown'],rows)
    paper=REPORT/'FINAL_PROJECT_REPORT.md';content=paper.read_text()
    if '## 16. Recovered physical inputs,' in content:
        before,tail=content.split('## 16. Recovered physical inputs,',1);_,after=tail.split('## Appendix A.',1)
        later=''
        if '## 21. Both trade directions:' in tail:
            later='## 21. Both trade directions:'+tail.split('## 21. Both trade directions:',1)[1].split('## Appendix A.',1)[0]
        content=before+text+'\n\n'+later+'\n\n## Appendix A.'+after
    else:content=content.replace('## Appendix A.',text+'\n\n## Appendix A.',1)
    content=content.replace('Full physical-feature strategies remain blocked for the extension by missing source clocks.',
        'Sections 16–19 subsequently recover 336 physical-input days, compare all 33 strategy variants and explain capital, Sharpe and the actual trade timeline.')
    content=content.replace('Full physical models lack valid extension inputs.',
        'A subsequent archived-weather reconstruction extends physical models over 336 matched 2026 days (sections 16–19).')
    paper.write_text(content);(REPORT/'PHYSICAL_EXTENSION_UPDATE.md').write_text(text)
    print('Saved full physical-input report, capital and Sharpe tables',flush=True)


if __name__=='__main__':run()
