from pathlib import Path
import json,shutil
import torch
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
B=Path(__file__).resolve().parents[2];R=B/'output/trading_physical_comparison';DEST=B/'code/reports/final_project/physical_comparison';DEST.mkdir(exist_ok=True)
G=['prices_calendar','plus_physical','plus_supply_buffer'];labels=['Prices + calendar','Add physical forecasts','Add supply buffers'];models=['ols','ridge','elastic_net','random_forest','lightgbm','xgboost','ann','rnn','lstm'];names=['OLS','Ridge','Elastic net','Random forest','LightGBM','XGBoost','ANN','RNN','LSTM'];m=pd.read_csv(R/'strategy_metrics.csv');a=pd.read_csv(R/'forecast_metrics.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.parse_math':False,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(13.5,7),sharey=True,sharex=True);colors=['#74838d','#1779a3','#16806c']
for ax,y in zip(axes,[2025,2026]):
 for k,g in enumerate(G):
  d=m.loc[m.group.eq(g)&m['style'].eq('hourly')&m.cost.eq(1)&m.year.eq(y)].set_index('model').reindex(models)
  ax.barh(np.arange(len(models))+(k-1)*.23,d.net_pnl,height=.22,color=colors[k],label=labels[k])
 ax.axvline(0,color='#556875',lw=.7);ax.set_yticks(np.arange(len(models)),names);ax.invert_yaxis();ax.set_xlabel('Simulated profit after assumed $1/MWh cost ($)');ax.set_title(str(y)+(' · 333 available days from February' if y==2025 else ' · 336 days through Dec 3'));ax.grid(axis='x',alpha=.15)
axes[0].legend(loc='lower left',bbox_to_anchor=(0,1.05),ncol=3,fontsize=9);fig.suptitle('Matched hourly strategy: same models, dates and account rules',y=.99,fontsize=16);fig.tight_layout(rect=(0,0.04,1,.94));fig.text(.01,.01,'Own physical forecasts. Frozen 2023 price-model fits, 2024 trading rules. $10m account, up to 1MW/hour. Final-archive historical replay.',fontsize=9);fig.savefig(DEST/'matched_hourly_profit.png',dpi=150);plt.close(fig)
for source,dest in [('strategy_metrics.csv','strategy_metrics.csv'),('forecast_metrics.csv','forecast_metrics.csv'),('median_strategy_metrics.csv','median_strategy_metrics.csv'),('design.json','design.json'),('verification.json','verification.json'),('ercot_vintages/coverage.json','ercot_forecast_coverage.json'),('ercot_vintages/substitution_strategy_metrics.csv','ercot_substitution_strategy_metrics.csv'),('ercot_vintages/substitution_forecast_metrics.csv','ercot_substitution_forecast_metrics.csv')]:shutil.copyfile(R/source,DEST/dest)
# Compact documentation tables use native source metrics, not a pooled leaderboard.
h=m.loc[m['style'].eq('hourly')&m.cost.eq(1)&m.year.eq(0)].pivot(index='model',columns='group',values='net_pnl').reindex(models)
rows=['| Model | Price/calendar profit | Add physical profit | Add buffers profit |','|---|---:|---:|---:|']
for model,label in zip(models,names):rows.append('| '+label+' | '+' | '.join(f'${h.loc[model,g]:,.2f}' for g in G)+' |')
body='''## 26. Matched physical-input comparison and direct ERCOT forecast check

The previous long-history ranking used price/calendar models and must not stand in for the project's physical models. This study refits nine estimator types with nested price/calendar, physical, and planning-buffer input sets, holding the rows, targets, estimator hyperparameters, model seed, selection procedure and account rules fixed. It does not claim every model benefits from more features.

### 26.1 Inputs, outputs and exact windows

Inputs are available at previous-day09:00 Central. The price control uses historical DA/RT prices and calendar terms. Physical features add our independent forecasts of load, wind and solar, forecast temperatures, net-load nonlinearities, ramps, daily forecast summaries and regional load history. The enhanced group adds planning supply-buffer proxies. No Henry Hub futures, live battery dispatch, outage or news variables enter this comparison. The physical MW forecasts are our own, not ERCOT's published vintages.

Each model predicts hourly RT and RT-minus-DA separately. Its block-average predicted spread selects one direction in the hourly strategy, then hourly RT forecasts determine limits. The daily-average strategy instead quotes around the mean hourly RT forecast. Trading thresholds/quote widths select only on2024. One neural fit uses400 squared-loss steps and seed17; its sequence is the delivery day's forecast covariates, with past prices encoded as lagged features. This is not a28-day historical-price LSTM or a comprehensive neural tuning study.

Train on275 available days April1–December31,2023. Validate on335 available days February1–December31,2024. Test on333 available days beginning February2025 and336 days in2026 throughDecember3. January2025 is absent from this physical cohort, so full-calendar comparisons across years are not warranted. Training and validation labels are checked against the next window's first decision. Fits and2024-selected trading rules remain frozen through both historical evaluation years. These years have already been explored and are not a newly untouched final test.

Each alternative starts with the same$10m research account, requests at most1MW/hour, rounds to integer MW and obeys the same2%daily/10%pending stress budgets,9000positive stress assumption,7-day cash delay and10%drawdown stop. The before/after$1/MWh figures keep the recorded positions fixed. These are research assumptions, not verified participant margin or all-in fees.

### 26.2 Matched results

Combined2025–2026 hourly-strategy profit after the assumed cost:

'''+ '\n'.join(rows)+'''

![Matched yearly hourly-strategy results](physical_comparison/matched_hourly_profit.png)

LightGBM improves trading profit with physical inputs in both years: price/calendar$1,792.48/$7,692.36 versus physical$2,059.68/$9,345.19 for2025/2026. However, its2026 RT MAE worsens from$24.28/MWh to$32.59/MWh. Trading limits and validation selection can improve the trade subset while overall point accuracy deteriorates. Random forest with supply buffers has the highest combined hourly profit among the27 fitted variants, but its2026 profit is lower than its price-only counterpart. Neither observation establishes a dependable future winner.

The LSTM results are mixed and often substantially worse in forecast MAE. More features, a single seed and a fixed400-step training budget do not establish an optimized physical neural model. The results motivate checking forecast quality, feature stability, regularization and neural training robustness, rather than concluding that physical drivers are irrelevant. All27 variants are also evaluated under the separate daily-average trading rule. Native files preserve MAE, RMSE, bias, evening error, spike error/recall, false alarms, annual profit, hit ratios, Sharpe, drawdowns and costs.

### 26.3 ERCOT-published inputs: tested but limited coverage

The public products are [load NP3-565-CD](https://www.ercot.com/mp/data-products/data-product-details?id=NP3-565-CD), [wind NP4-732-CD](https://www.ercot.com/mp/data-products/data-product-details?id=NP4-732-CD), and [solar NP4-737-CD](https://www.ercot.com/mp/data-products/data-product-details?id=NP4-737-CD). We recovered13 complete matched delivery days:November11–17 andNovember28–December3,2026. Original DocIDs, raw reports, hashes and publication timestamps are retained. Each admitted report posted at least5minutes before prior-day09:00 and was at most3hours old. The5-minute receipt delay is an assumption; this is not a certified historical receipt tape.

We compare price-only, our physical forecasts, replacement of load alone with ERCOT load, and replacement of load/wind/solar together. All derived net-load/ramp/buffer features update consistently. Frozen model weights and2024 rules do not change. For LightGBM, the matched13-day hourly profit is−$325.13 with our physical/buffer inputs and+$53.10 with ERCOT load substituted. Replacing all three gives the same profit in this short sample. This is an input-substitution diagnostic: the receiver model was trained on our own forecasts, not ERCOT forecasts. Changes may reflect input-distribution shifts and different wind/solar quantity definitions. ERCOT wind/solar forecasts represent uncurtailed potential, while our models target realized output.

A full ERCOT-trained2025–2026 comparison is not complete. Original2023–2024 ERCOT forecast training vintages are missing from the available data, and current public listings expose roughly one week. No later forecast or realized generation was substituted for an unavailable historical forecast. The saved native13-day results must not be presented as a long-run ERCOT-trained winner.

### 26.4 Reproduction and evidence

Run `PYTHONPATH=code python -m powerforecast.trading_physical_comparison` for the main ablation and `PYTHONPATH=code python -m powerforecast.trading_ercot_input_check` for the native forecast replacement check. Public capture uses `code/scripts/collect_trading_ercot_vintages.py`. Run `code/scripts/check_physical_comparison_artifacts.py` for saved cohort, price-feature, label-time, order-size and ledger-parity assertions. Results, frozen weights and orders are local under `output/trading_physical_comparison`. The offline10-slide presentation now promotes this matched comparison. No remote push or PR modification was made.

'''
paper=B/'code/reports/final_project/FINAL_PROJECT_REPORT.md';s=paper.read_text();start='## 26. Matched physical-input comparison';end='## Appendix A.'
if start in s:s=s[:s.index(start)]+s[s.index(end):]
s=s.replace(end,body+end,1);paper.write_text(s)
ctx=B/'code/reports/model_orchestrations/trading_strategies/PHYSICAL_COMPARISON.md';ctx.write_text('# Physical-input model orchestration\n\n'+body.replace('## 26. Matched physical-input comparison and direct ERCOT forecast check','## Scope'))
for model,label in zip(models,names):
 folder=ctx.parent/'physical_comparison'/model;folder.mkdir(parents=True,exist_ok=True)
 (folder/'README.md').write_text(f'# {label}: matched physical comparison\n\nInputs: identical price/calendar features, then physical forecasts, then supply-buffer features. All forecasts must be available before previous-day09:00 Central. See [full orchestration](../../PHYSICAL_COMPARISON.md) for definitions and exact dates.\n\nModel: {label}, with the same estimator settings and seed across the three input sets. Fit separately to hourly RT and RT-minus-DA targets.\n\nOutputs: hourly RT forecast and spread forecast. The hourly policy selects block direction from the mean spread and sets hourly limits. The daily-average policy quotes around the daily mean RT forecast.\n\nSaved files: output/trading_physical_comparison/models/<group>__{model}/ contains weights, input names, predictions and both trading ledgers. The main weights train on2023;2024 selects policy buffers;2025/26 historical results remain separate from the2013–2026 price-only study. Native ERCOT substitutions are only a13-day diagnostic, not a model trained on ERCOT forecast history.\n')
print(DEST)
