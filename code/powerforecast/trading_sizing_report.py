"""Offline review of model and sizing results, without refitting or selecting live rules."""
import base64
import html
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .trading_sizing import OUT,BASE

LABELS={'constant_1mw':'1MW requested, with common account caps',
 'inverse_volatility':'Smaller when volatility rises',
 'inverse_variance':'Stronger volatility reduction',
 'edge_over_variance':'Forecast advantage / variance',
 'empirical_tail_budget':'Earlier worst-tail loss budget',
 'fractional_kelly_approx':'10% approximate Kelly, capped'}


def figure_html(fig,name):
    fig.tight_layout();fig.savefig(OUT/name,dpi=155)
    buf=io.BytesIO();fig.savefig(buf,format='png',dpi=155);plt.close(fig)
    return '<img alt="'+html.escape(name)+'" src="data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()+'">'


def run():
    m=pd.read_csv(OUT/'sizing_metrics.csv')
    original=pd.read_csv(BASE/'output/next_day_trading/metrics.csv')
    expanded=pd.read_csv(BASE/'output/trading_model_expansion/model_metrics.csv')
    basic=m.loc[(m.capital==5000000.)&(m.granularity_mw==.01)&(m.cost==1.)].copy()
    primary=basic.loc[~basic.policy.str.endswith('_matched_constant')].copy()
    deltas=[]
    for r in primary.itertuples():
        match=basic.loc[basic.model.eq(r.model)&basic.policy.eq(r.policy+'_matched_constant')]
        if len(match):
            b=match.iloc[0]
            deltas.append(dict(model=r.model,policy=r.policy,net_pnl=r.net_pnl,
                matched_constant_net=b.net_pnl,delta_profit=r.net_pnl-b.net_pnl,
                max_drawdown=r.max_drawdown,matched_drawdown=b.max_drawdown,
                delta_drawdown=r.max_drawdown-b.max_drawdown,filled_mwh=r.filled_mwh,
                matched_filled_mwh=b.filled_mwh))
    comparisons=pd.DataFrame(deltas)
    comparisons.to_csv(OUT/'matched_sizing_comparisons.csv',index=False)
    original=original.loc[original.year.eq(2025)&original.cost.eq(1.),['model','net_pnl','worst_day']]
    expanded=expanded.loc[expanded.year.eq(2025)&~expanded.model.str.contains('_matched'),['model','net_pnl','worst_day']]
    ranking=pd.concat([original,expanded]).sort_values('net_pnl',ascending=False)
    ranking.to_csv(OUT/'constant_size_model_ranking.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True)
    for ax,model in zip(axes.flat,['sell_recent','sell_lightgbm','sell_xgboost','sell_lstm']):
        for policy,col in [('constant_1mw','#667487'),('inverse_volatility','#087e78'),('inverse_variance','#bd7737')]:
            d=pd.read_csv(OUT/f'{model}_{policy}_daily.csv')
            ax.plot(pd.to_datetime(d.delivery_date),d.net_pnl.cumsum(),label=policy,color=col,lw=1.8)
        ax.set_title(model.replace('_',' '));ax.axhline(0,lw=.5,color='black');ax.set_ylabel('Cumulative net $')
        ax.grid(alpha=.15);ax.tick_params(axis='x',rotation=20)
    axes[0,0].legend(fontsize=8)
    chart=figure_html(fig,'sizing_cumulative_comparison.png')
    fig,axes=plt.subplots(1,2,figsize=(12,3.7))
    for ax,model in zip(axes,['sell_recent','sell_lightgbm']):
        d=pd.read_csv(OUT/f'{model}_inverse_volatility_daily.csv')
        ax.scatter(d.volatility,d.submitted_mw,alpha=.35,s=14,color='#087e78')
        ax.set(title=model.replace('_',' '),xlabel='Earlier 60-day block volatility ($ per 1MW)',ylabel='Submitted MW')
        ax.grid(alpha=.15)
    scatter=figure_html(fig,'quantity_vs_volatility.png')
    tables=[]
    for model in ['sell_recent','sell_lightgbm','sell_xgboost','sell_random_forest','sell_ann','sell_rnn','sell_lstm']:
        subset=primary.loc[primary.model.eq(model),['policy','net_pnl','max_drawdown','worst_day','avg_submitted_mw','filled_mwh']].copy()
        subset['policy']=subset.policy.map(LABELS)
        tables.append('<details '+('open' if model=='sell_lightgbm' else '')+'><summary>'+model.replace('_',' ')+'</summary>'+subset.to_html(index=False,float_format=lambda x:f'{x:,.2f}')+'</details>')
    winners=primary.loc[~primary.model.isin(['no_trade','recent_spread'])].sort_values('net_pnl',ascending=False).head(12)
    cost=m.loc[(m.capital==5000000.)&(m.granularity_mw==.01)&(m.cost==5.)&~m.policy.str.endswith('_matched_constant'),['model','policy','net_pnl']].rename(columns={'net_pnl':'net_at_5_cost'})
    winners=winners.merge(cost,on=['model','policy'],validate='one_to_one')
    winners=winners[['model','policy','net_pnl','net_at_5_cost','max_drawdown','worst_day','avg_submitted_mw']]
    winners.to_csv(OUT/'exploratory_sizing_leaderboard.csv',index=False)
    audit=json.loads((BASE/'output/trading_model_expansion/feature_audit.json').read_text())
    audittext=''.join('<li><b>'+html.escape(r['group'])+'</b>: '+html.escape(str(r['admitted']))+'. '+html.escape(r['limit'])+'</li>' for r in audit)
    examples=[]
    for model in ['sell_recent','sell_lightgbm']:
        d=pd.read_csv(OUT/f'{model}_inverse_volatility_daily.csv')
        active=d.loc[d.submitted_mw.gt(0)]
        for tag,part in [('Lower recent volatility',active.nsmallest(1,'volatility')),('Higher recent volatility',active.nlargest(1,'volatility'))]:
            if len(part):
                r=part.iloc[0]
                examples.append(dict(model=model,example=tag,delivery_date=r.delivery_date,earlier_volatility=r.volatility,
                    requested_mw=r.desired_mw,submitted_mw=r.submitted_mw,actual_net_pnl=r.net_pnl))
    pd.DataFrame(examples).to_csv(OUT/'sizing_trade_examples.csv',index=False)
    report='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ERCOT position sizing research</title><style>body{font:18px/1.55 Arial,sans-serif;color:#203548;background:#fafaf7;max-width:1180px;margin:40px auto;padding:20px}h1{font-size:38px;line-height:1.15}h2{margin-top:45px;font-size:27px}h3{font-size:21px}a{color:#087e78}.lead{font-size:23px}.note{border-left:4px solid #b77632;background:#f3ede1;padding:16px 22px}img{max-width:100%;height:auto}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}td,th{padding:9px;border-bottom:1px solid #d8dfe2;text-align:right}td:first-child,th:first-child{text-align:left}details{margin:20px 0;border:1px solid #d8dfe2;padding:15px;overflow:auto}summary{font-size:21px;font-weight:bold;cursor:pointer}li{margin-bottom:9px}.scroll{overflow:auto}.formula{font-size:23px;color:#087e78;font-weight:bold}</style><h1>How much should the model trade?</h1><p class="lead">The forecast chooses the direction. The sizing rule chooses the MW quantity. We now test both under the same loss budget and capital lock.</p><p class="note"><b>Historical research, not a verified executable strategy.</b> 2025 is an already-examined period. The rankings below describe exploratory results. The $5 million base account, 7-day cash lock, stress prices and 0.01MW granularity are assumptions. Actual dated-contract quote and margin evidence remains outstanding.</p><h2>1. The model experiment</h2><p>Added seasonal OLS, dynamic OLS, elastic net, random forest, XGBoost, ANN, RNN, LSTM, AR(1) and ARMA(1,1), plus LightGBM feature ablations. Train in 2023, choose auction buffers in 2024, then evaluate fixed rules on the same 333 available 2025 peak days. The neural sequence uses tomorrow’s forecast covariates and historical price lags, never tomorrow’s actual prices.</p><details><summary>All constant-size model results before the new account constraints</summary>'''+ranking.to_html(index=False,float_format=lambda x:f'{x:,.2f}')+'''</details><h2>2. Six quantity rules</h2><p class="formula">Inverse volatility: requested MW = reference volatility ÷ recent volatility</p><p>If recent volatility doubles, this rule halves the proposed position. Inverse variance reduces it fourfold. The other challengers use forecast advantage divided by variance, earlier worst-tail losses, or a conservative approximate Kelly calculation. All are subject to the same limits. Volatility uses the full daily peak block, preserving the correlation among its hours.</p><p>Reference volatility and comparison quantities come from 2024 calibration. At each 2025 order, the risk window uses only earlier completed peak days available by the forecast cutoff. Tomorrow’s outcome cannot determine today’s size.</p>'''+scatter+'''<h2>3. The account can override the model</h2><p>Every proposed block must satisfy a 2% daily stress-loss budget, a 10% total reserve budget across unsettled positions and a 3MW ceiling. Quantities round down. We hold the stress reserve for seven calendar days and reuse profit only at the assumed cash date. Compare 0.01MW research quantities with whole 1MW quantities and a $100,000 account.</p><p>“Constant 1MW” means 1MW requested before these common caps. Its profit can differ from the earlier replay because overlapping obligations now compete for capital. The cash lock is a conservative scenario, not an official margin model.</p><h2>4. Did sizing improve the result?</h2>'''+chart+'''<p>A higher dollar profit may simply come from taking more risk. Each dynamic rule therefore also has a constant-size comparison calibrated to its average active-day quantity in 2024. Check PnL per MWh, actual exposure, worst losses and drawdown. Equal calibration exposure does not guarantee equal evaluation exposure.</p>'''+''.join(tables)+'''<details><summary>Comparisons against calibrated constant exposure</summary><div class="scroll">'''+comparisons.to_html(index=False,float_format=lambda x:f'{x:,.2f}')+'''</div></details><details><summary>Actual historical sizing examples</summary>'''+pd.DataFrame(examples).to_html(index=False,float_format=lambda x:f'{x:,.3f}')+'''</details><h2>5. Exploratory highest-profit combinations</h2><p>This is a descriptive leaderboard across already-examined 2025 dates, not a rule selected before seeing an independent test. Costs are assumed per filled MWh and fixed access/funding costs are not verified.</p><div class="scroll">'''+winners.to_html(index=False,float_format=lambda x:f'{x:,.2f}')+'''</div><h2>6. What happened to the extra inputs?</h2><ul>'''+audittext+'''</ul><p>Battery fleet training coverage has 31 days and one unique rating. The matched Ridge and tree controls therefore cannot identify a fleet effect. Neural extrapolation to larger future ratings can change outputs without having learned any battery relationship. We retain those diagnostics separately and exclude them from primary rankings.</p><h2>7. Research grounding and the next test</h2><p><a href="https://www.nber.org/papers/w22208">Moreira &amp; Muir</a> motivate lagged-volatility exposure reduction. <a href="https://web.stanford.edu/~boyd/papers/kelly.html">Busseti, Ryu &amp; Boyd</a> motivate controlling drawdown in growth-based allocation. <a href="https://scholarsmine.mst.edu/ele_comeng_facwork/4384/">Mehdipourpicha &amp; Bo</a> study risk-constrained electricity virtual bids. These papers motivate challengers, not proof of ERCOT profit. Our tail budget is not the full CVaR optimizer and our Kelly rule is a capped quadratic approximation.</p><p>The next valid decision is to freeze a candidate and evaluate new dates with certified forecast vintages, actual entry/execution evidence, venue quantity requirements, fees and daily margin marks. No trade orders or PR updates have been sent.</p><p>Saved code and explainers: code/reports/model_orchestrations/position_sizing/README.md. Supporting ledgers, metrics, features and fitted models remain local in the repository’s output folders.</p></html>'''
    findings='''<h2>What this run found</h2><ul><li><b>Volatility sizing is not a general improvement.</b> For the original LightGBM sell rule, profit increased from about $2,865 to $3,242, while drawdown increased from $1,319 to $1,866 under the common account assumptions.</li><li><b>The median sell rule deteriorated.</b> Inverse-volatility sizing earned about $2,108 versus $5,467 for the constrained 1MW-requested rule. It also lost about $611 against its calibrated constant-exposure comparison.</li><li><b>New models change the candidates.</b> Under common account caps, constant-requested random-forest sell earned about $2,591 with a $254 observed drawdown, while XGBoost sell earned about $4,375 with a $1,412 drawdown. These are exploratory sample results.</li><li><b>LSTM did not establish an advantage.</b> Its constrained constant-size sell rule lost about $965. Inverse-volatility sizing lost about $1,267.</li></ul><p>Low recent volatility does not predict the absence of an electricity-price jump. Some sizing rules repeatedly hit the same stress cap, so different formulas can produce identical quantities. Additional profit from larger exposure must not be described as a better forecast or lower risk.</p>'''
    report=report.replace('<h2>1. The model experiment</h2>',findings+'<h2>1. The model experiment</h2>')
    path=OUT/'POSITION_SIZING_RESEARCH.html';path.write_text(report)
    print('Saved',path)
    print(comparisons.loc[comparisons.model.isin(['sell_recent','sell_lightgbm','sell_lstm','sell_xgboost'])&comparisons.policy.eq('inverse_volatility')].to_string(index=False))


if __name__=='__main__':run()
