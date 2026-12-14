"""Package the completed long-history evidence and model explanations."""
from pathlib import Path
import json,shutil
import torch
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from powerforecast.trading_physical_history import OUT
B=Path(__file__).resolve().parents[2];DEST=B/'code/reports/final_project/historical_physical_comparison'
G=['prices_calendar','physical_seasonal','physical_seasonal_history','physical_history_weather_2021'];GN=['Prices/calendar','Add seasonal physical forecasts','Add delayed physical history','Add available weather'];COL=['#758690','#2681a7','#16806c','#8b5b88']

def table(f):
 return '| '+' | '.join(map(str,f.columns))+' |\n|'+'|'.join(['---']*len(f.columns))+'|\n'+'\n'.join('| '+' | '.join(str(x) for x in r)+' |' for r in f.itertuples(index=False,name=None))+'\n'

def main():
 verification=json.loads((OUT/'verification.json').read_text());assert verification['status']=='passed';DEST.mkdir(exist_ok=True);m=pd.read_csv(OUT/'strategy_metrics.csv');a=pd.read_csv(OUT/'forecast_metrics.csv');design=json.loads((OUT/'model_grid_design.json').read_text());records=[]
 for window in ['expanding','rolling_3y']:
  for style in ['hourly','daily_average']:
   d=m.loc[m.window.eq(window)&m['style'].eq(style)&m.cost.eq(1)&m.year.gt(0)];bench=d.loc[d.model.eq('recent_hour_median')].set_index('year').net_pnl
   for (group,model),z in d.groupby(['group','model']):
    p=z.set_index('year').net_pnl;stable=p[p.index>=2013];records.append(dict(window=window,style=style,group=group,model=model,all_years_profit=float(p.sum()),profit_2013_onward=float(stable.sum()),profitable_years=int(p.gt(0).sum()),years_beating_recent_hour_median=int(p.gt(bench).sum()),every_year_beats_recent_hour_median=bool(p.gt(bench).all()),net2025=float(p.loc[2025]),net2026=float(p.loc[2026])))
 summary=pd.DataFrame(records);summary.to_csv(DEST/'consistency.csv',index=False)
 for filename in ['strategy_metrics.csv','forecast_metrics.csv','model_grid_design.json','data_contract.json','actual_physical_coverage.csv','fuel_schema_audit.json','verification.json','latest_input_refresh.json','recent_rich_features.json','weather_component_audit.json','classical_convergence.csv','peak_ar_revision.json','shared_account_correction.json']:
  shutil.copyfile(OUT/filename,DEST/filename)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.parse_math':False,'axes.spines.top':False,'axes.spines.right':False})
 fig,axes=plt.subplots(2,1,figsize=(13,8),sharex=True)
 for ax,(style,title) in zip(axes,[('hourly','Hourly direction and limits'),('daily_average','Daily-average quotes')]):
  for group,label,color in zip(G,GN,COL):
   d=pd.read_csv(OUT/f'ledgers/expanding/{group}/lightgbm/{style}_daily.csv',parse_dates=['delivery_date']);ax.plot(d.delivery_date,d.net_pnl.cumsum(),label=label,color=color,lw=1.4)
  ax.axhline(0,color='#7b8990',lw=.6);ax.set_title('LightGBM · '+title);ax.set_ylabel('Accumulated simulated profit ($)');ax.grid(alpha=.15)
 axes[0].legend(ncol=2,fontsize=9);axes[-1].set_xlabel('Delivery date');fig.suptitle('Long-history matched physical ablation: expanding price-model training',fontsize=15);fig.tight_layout(rect=(0,.045,1,.96));fig.text(.01,.012,'2011–Dec3,2026. December2010 warmup. Same1MW maximum and10m research account. $1/MWh assumed cost. Startup2011/12 provisional.',fontsize=9);fig.savefig(DEST/'long_history_equity.png',dpi=150);plt.close(fig)
 # All model and input definitions, with explicit point-in-time conventions.
 dictionary=[]
 for group in G:
  x=pd.read_parquet(OUT/f'inputs_{group}.parquet')
  for c in x:
   if c.startswith('calendar_'):unit='dimensionless';meaning='Known delivery-calendar Fourier term';clock='Known before decision'
   elif c.startswith('market_'):unit='USD/MWh';meaning='Historical market price, summary or lag';clock='RT hour ended plus1h assumption; already-cleared current-dayDA. Never tomorrowDA.'
   elif c.startswith('historical_49d_'):unit='MW';meaning='Past load, regional load or reported generation';clock='49daylag;45dayassumedphysicalavailability'
   elif c.startswith('archived_'):unit='C,m/s,pct,or derived as named';meaning='Originalforecastweather, heating/cooling gaps, wind powers or known solar geometry';clock='Modelinit/publication/available<=issue. Archivesstart2021.'
   elif c.startswith('rich_'):unit='MW/GW/fraction/asnamed';meaning='Ownweatherphysicalforecast,regionalforecast or planningproxy';clock='Past-onlyupstreamfit;45daylabeldelay;weatheradmissioncheck. Not ERCOTpublishedMWforecast.'
   elif 'unavailable' in c or 'flag' in c:unit='0/1';meaning='Explicit missingness or unreported quantity flag';clock='Known at decision'
   else:unit='MW';meaning='Ownpast-onlyseasonalphysicalforecast or residualafterreportedrenewables';clock='Monthlyfit onpreceding3years oflabels aged45days'
   if 'flag' in c or 'unavailable' in c or c.endswith('_available') or c.endswith('_present'):unit='0/1'
   elif c.endswith('_cube'):unit='m^3/s^3'
   elif c.endswith('_square'):unit='m^2/s^2'
   elif '_hdd' in c or '_cdd' in c or 'temperature_' in c:unit='degreesC'
   elif 'cloud_cover_forecast_pct' in c:unit='percent'
   elif 'wind_speed_80m_forecast_m_s' in c:unit='m/s'
   elif 'daylight_' in c:unit='dimensionlesssolar geometry proxy'
   elif 'fraction' in c:unit='fraction'
   elif c.endswith('_mw_ramp'):unit='MW change per delivery hour'
   elif c.endswith('_gw') or 'below5gw' in c:unit='GW'
   elif c.endswith('_mw'):unit='MW'
   dictionary.append(dict(group=group,feature=c,unit=unit,definition=meaning,availability=clock))
 pd.DataFrame(dictionary).to_csv(DEST/'feature_dictionary.csv',index=False)
 leaderboard=summary.loc[summary.window.eq('expanding')&summary['style'].eq('hourly')].sort_values('profit_2013_onward',ascending=False).head(10).copy()
 for c in ['all_years_profit','profit_2013_onward','net2025','net2026']:leaderboard[c]=leaderboard[c].map(lambda v:f'${v:,.2f}')
 body='''## 27. All usable price history from December2010, with physical and weather ablations

### 27.1 Scope and market boundary

The comparable North Hub nodal DA/RT series begins December1,2010, matching ERCOT's [nodal-market go-live](https://www.ercot.com/files/docs/2012/07/02/ercot_accounting_of_costs_and_revenues_nodal_market.pdf). No January–November2010 nodal returns were fabricated or spliced from the earlier zonal market. All31 December days contribute training, calibration or history. The first2011 fit has15 training days and14 validation days, and2012 initially has30 training days. Those startup years are explicitly provisional. The main robustness view also reports2013onward.

The final matched cohort has5815 scored days from2011 throughDecember3,2026: all2025days,337 days in2026, and one incomplete2013operating day excluded. This differs from the earlier weather-filtered333/336-day recent cohort. Native load and generation records from2007 support physical warmup. Earlier raw records remain saved. Ambiguous legacy quarter headers, unreconciled fuel/day totals and conservatively excluded DSTfuel days remain in the rejection audit, rather than being guessed into timestamps.

### 27.2 Four input groups and information timing

Group1uses price history and calendar features. Group2 adds independent seasonal load/wind/solar forecasts, fitted monthly on the preceding three years of physical labels with a45-day assumed publication lag. Early solar that was not separately reported stays missing, with a flag. Group3 additionally uses49-day-old load, eight regional demand series and reported generation by fuel. Gas generation is MWof electricity output, not a HenryHub quote. Past thermal output is not actual reserve headroom.

Group4uses all saved original NOAAHRRRtemperature/wind/cloud forecasts available from2021, with per-record modelinit/publication/available time checks. Independent annual weather-residual corrections to our seasonal MWforecasts begin2022, trained only on physical labels matured under the same45-day convention. Known solar geometry, heating/cooling gaps and wind-speed powers complement the raw forecasts. Published planning capacity and regional forecasts enter only where their historical records exist. In price-model folds before2023 there are no weather-training observations, so this version explicitly aliases group3, rather than pretending a weather coefficient could be learned. The first weather-trainable price test is2023. These are our own physical forecasts, not a recovered ERCOTMWforecast vintage history.

The45-day physical availability lag is a declared retrospective assumption motivated by delayed settled monthly reporting. Current annual archives may contain later revisions; no fully certified original receipt tape is available. Chronological label/feature checks prevent future delivery observations from entering predictors, but do not certify historical revision availability. The standalone13-day direct ERCOTforecast substitution check remains separate.

The latest2026native load refresh extends cached observations throughOctober and recovers regional values. Every pre2026feature row was verified unchanged before activation. Original forecasts/weights and source hashes remain stored, while2026test inputs use the fuller archive. No future actual weather is substituted for an unavailable forecast.

### 27.3 Models, windows and trading policies

Nine fitted types are OLS, ridge, elastic net, random forest, LightGBM, XGBoost, feed-forwardANN, RNN and LSTM. Every native fit predicts hourly RT and RT-minus-DA separately. Hyperparameters match across input groups. Forests use64trees capped atdepth8, minleaf40, max_features0.5 and max_samples0.7, with eligible history retained for bagging. Neural models use400 squared-loss steps and seed17; the sequence is the delivery-day covariate curve, with historical information represented in lag features. This is a finite fixed-budget experiment, not a claim of optimized neural performance.

Each group also has fixed equal-mean and median combinations of the nine native model forecasts. Six standalone price controls comprise recent-hour median, recent-weekday/hour median, full-history weekday/hour median, Fourier-onlyOLS, AR(1) and ARMA(1,1). The ARcontrols fit the daily16-hourpeakmean, then forecast from the last completedD−2state without smoothing or future observations. They are deliberately flat hourly controls. The weekday controls collapse repeated local-hour observations before shifting, preventing fallback-hour lookahead.

Two nested chronological windows are tested. Expanding price-model fits retain eligible history fromDecember2010. Three-year rolling fits retain the three training years preceding the validation year. The intervening year selects trading buffers/quote widths, then the following year is evaluated. Label availability is purged against the next decision cutoff. For2026, expanding training endsDecember30,2024,2025validates and2026tests. Rolling training begins2022. These historical periods have already been explored, so the ranking is retrospective rather than an untouched final test.

Two policies use the forecasts: one block direction with individual hourly limits, and separate two-sided hourly quotes around a daily RTpeak estimate. Both include buys, sells and no-trade decisions. Actual DAclearing prices determine simulated fills only after order decisions, and hourly RTaverages determine settlement. Neither policy certifies actual ICEfutures execution or an all-or-none daily block fill.

There are128annual group/window configurations, including24 early rich-input aliases. Fifty model/input versions per window and100 alternative model/window account paths yield1600forecast metric rows and6800strategy metric rows including yearly totals. Alternatives are not one summed portfolio. Each starts with the same10m research account, requests at most1MW/hour, uses integer quantities and identical risk limits. Accounts remain continuous across years with no top-ups or annual reset. Before/after$1/MWh cost uses the same recorded positions. The$9,000positive stress,2%/10%reserve budgets,7-day cash delay and10%drawdown stop are research assumptions, not certified participant margin or funding requirements.

### 27.4 Results and consistency

**December 6, 2026 account correction:** earlier hourly results were incorrectly truncated by a legacy standalone $100,000-account 10% loss stop before entering the intended continuous $10m account. The corrected replay emits unmanaged auction proposals and applies risk controls once, in the shared account. Models, forecasts, validation thresholds, daily-average paths and forecast MAEs are unchanged. All old hourly PnL/Sharpe rankings and the prior claim that every hourly version lost in 2019 are superseded. The pre-correction ledgers and metrics are preserved under `output/trading_physical_history/pre_shared_account_fix_20261206/`. Current tables use the corrected replay; see `shared_account_correction.json`.

The following is the retrospective expanding-window hourly ranking by2013onward profit, excluding startup years from that ranking only. The account path remains continuous from2011. Use the companion files for every model, year, window, both policies, costs, Sharpe, hit ratios and drawdowns.

'''+table(leaderboard)+'''

![Long-history matched cumulative results](historical_physical_comparison/long_history_equity.png)

The annual and cumulative charts distinguish forecasting accuracy from trading outcomes. Added inputs can worsen point MAE while changing which orders clear profitably. A high hit rate can coexist with losses when rare adverse RTmoves outweigh many small gains. Earlier SHAP figures belong to their original model fits and are not explanations of these refitted long-history models. Test-year model ranking, removing extreme days or choosing a favorable window after seeing returns must not be treated as a precommitted tradable selection rule. Fixed access costs, funding and actual collateral requirements remain unverified.

### 27.5 Reproduction and saved model contracts

The source modules are `trading_physical_history_data.py` and `trading_physical_history.py`. `build_historical_weather_inputs.py` admits all saved forecastweather and creates the own weather-correction models. `add_recent_physical_history.py` fits the recent richer variants and creates explicit early aliases. `refine_peak_ar_controls.py` preserves and updates earlier control checkpoints to the peak target and adds the two weekday median controls. `verify_physical_history.py` checks cohort parity, annual label purges, model budgets, time cutoffs and cashflow arithmetic. `build_physical_history_report.py` builds the offline10-slide deck.

The paper's `historical_physical_comparison` folder contains native metrics, consistency tables, the detailed input dictionary, source/rejection/timing audits and verification. Fitted parameters, preprocessing bundles, original and revised source snapshots, full forecasts and order ledgers stay in `output/trading_physical_history`. The richer group's early `MODEL_ALIAS.json` files point to the actual simpler model weights. No confidential slides, credentials, live orders or remote PRchanges are involved.

'''
 paper=B/'code/reports/final_project/FINAL_PROJECT_REPORT.md';s=paper.read_text();start='## 27. All usable price history';end='## Appendix A.'
 if start in s:s=s[:s.index(start)]+s[s.index(end):]
 s=s.replace(end,body+end,1);paper.write_text(s)
 root=B/'code/reports/model_orchestrations/trading_strategies/history_from_2010';root.mkdir(exist_ok=True);(root/'README.md').write_text('# Long-history model orchestration\n\n'+body.replace('historical_physical_comparison/long_history_equity.png','long_history_equity.png'));shutil.copyfile(DEST/'long_history_equity.png',root/'long_history_equity.png')
 shutil.copyfile(DEST/'feature_dictionary.csv',root/'feature_dictionary.csv')
 descriptions={'ols': 'Add up the feature values multiplied by learned coefficients, plus an intercept. Coefficients describe conditional associations, not causal effects.', 'ridge': 'A linear equation like OLS, with a penalty that shrinks large coefficients to reduce unstable fits.', 'elastic_net': 'A linear equation with penalties that shrink coefficients and can remove weak features.', 'random_forest': 'Average 64 bounded decision trees, each trained on a sample of eligible observations and feature choices.', 'lightgbm': 'Add a sequence of small decision trees. Each new tree corrects errors left by earlier trees.', 'xgboost': 'Add regularized decision trees sequentially, learning nonlinear relationships and interactions.', 'ann': 'A feed-forward neural network maps each hourly feature vector to a number. Inputs are imputed, scaled and clipped using training-only transformations.', 'rnn': 'A recurrent neural network reads the delivery-day sequence of covariates and returns hourly numbers. It uses historical prices as lag features; it is not a multiweek raw-price sequence model.', 'lstm': 'A gated recurrent neural network reads the delivery-day covariate sequence. Gates retain or forget internal information. Historical prices enter as lag features. It uses 400 squared-error training steps, not extensive architecture tuning.', 'ar1': 'Fit tomorrow’s daily peak-price process using a constant and its previous daily value. At the prior-day morning cutoff the last fully observed peak is two delivery days earlier, so forecast two state transitions. Output is flat across peak hours.', 'arma11': 'Like the daily peak AR control, with an additional recent-error state. Fit parameters on training data, filter observations only through the permitted past state, and forecast two state transitions. No future smoothing.', 'fourier_ols': 'A linear equation using smooth sine and cosine calendar waves. It describes recurring daily, weekly and annual patterns without physical drivers.', 'recent_hour_median': 'Use the median RT price for the same local hour over 27 past delivery days beginning two days before delivery. The spread forecast subtracts the corresponding historical DA median.', 'median_weekday4': 'Use the median of the previous four matching weekday/hour observations. Repeated local hours are collapsed within each past day before shifting.', 'median_weekday_full': 'Use the median of all earlier matching weekday/hour observations. This benchmark updates its historical summary as new past observations arrive.', 'combined_mean': 'Take the equal-weight arithmetic average of the nine native model forecasts. No weights are chosen using test results.', 'combined_median': 'Take the middle of the nine native model forecasts. This reduces sensitivity to one extreme forecast. No test-fitted combination weights.'}
 for model in ['ols','ridge','elastic_net','random_forest','lightgbm','xgboost','ann','rnn','lstm','ar1','arma11','fourier_ols','recent_hour_median','median_weekday4','median_weekday_full','combined_mean','combined_median']:
  p=root/model;p.mkdir(exist_ok=True);(p/'README.md').write_text(f'# {model}\n\nInputs: see [complete model contract](../README.md) and [input dictionary](../feature_dictionary.csv). Four nested input variants where applicable. Mathematical/median controls remain price-only. All decision inputs must precede prior-day09:00Central under the stated publication conventions.\n\nModel: {descriptions[model]} Fitted models predict hourly NorthHubRT and RTminusDA independently. Fixed combinations use the9native models. AR/ARMA produce a flat forecast from the daily peak-price process. Median controls use strictly earlier corresponding hours.\n\nOutputs: RTlevel and spread forecast, then hourly-direction/limit orders or daily-average quote orders. Recorded DAclearing prices determine fills after decision; RTprices settle positions. Neither output is an observed ICEfutures entry quote.\n\nTraining: expanding or rolling3years, prior-year validation, next-year test.2010December initialhistory,2011/12provisional,2023+ richer weather only once trainable.\n\nArtifacts: output/trading_physical_history/models/<input_version>/<year>/<window>/<group>/ stores native weights and transformations. Early richer variants point to another folder with MODEL_ALIAS.json. Ledgers are in ledgers/<window>/<group>/<model>/. Source indices and verification identify the frozen version.\n')
 handoff=B/'code/reports/final_project/HANDOFF_CONTEXT.md'
 heading='## Long-history physical-input extension (December 4, 2026)'
 note=heading+'\n\nCompleted matched annual tests from 2011 through December 3, 2026 (5815 days), using December 2010 as initial price history and 2007+ physical records for warmup. Startup 2011/12 is provisional. See section 27 of FINAL_PROJECT_REPORT.md and presentations/da_rt_review/HISTORY_FROM_2010.html.\n\nThere are 128 annual group/window jobs (24 explicit early rich-input aliases), 100 alternative model/window account paths, 1600 forecast metric rows and 6800 yearly/total strategy metric rows. Both expanding and rolling-three-year training, two trading policies, both directions and fixed-position $0/$1-MWh cost views are included. Fitted models, preprocessing, predictions and ledgers remain under output/trading_physical_history. Inputs and outputs are defined in reports/model_orchestrations/trading_strategies/history_from_2010/.\n\nPhysical-history inputs use a declared 45-day availability assumption and 49-day observed lags. Revised annual archives are not a certified original receipt tape. Original archived weather begins 2021, own weather corrections 2022 and weather-trainable price tests 2023; earlier rich variants alias the simpler model. This does not recover historical ERCOT MW forecast vintages. The 13-day direct ERCOT substitution remains separate. No real ICE quotes or executions are claimed. Remote PRs were not changed.\n'
 old=handoff.read_text() if handoff.exists() else ''
 if heading in old:old=old[:old.index(heading)].rstrip()+'\n'
 handoff.write_text(old+'\n'+note)
 print(DEST)

if __name__=='__main__':main()
