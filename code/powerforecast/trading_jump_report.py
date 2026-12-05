"""Save an offline explanation of observed hit rates and stochastic sizing tests."""
import base64
import io
import json
import html
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .trading_jump_sizing import OUT,PREVIOUS,paths_for


def picture(fig,name):
    fig.tight_layout();fig.savefig(OUT/name,dpi=150)
    stream=io.BytesIO();fig.savefig(stream,format='png',dpi=150);plt.close(fig)
    return '<img alt="'+html.escape(name)+'" src="data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode()+'">'


def run():
    hits=pd.read_csv(OUT/'existing_strategy_hit_ratios.csv')
    selected=['sell_random_forest','sell_xgboost','sell_ann','sell_lightgbm','sell_recent','sell_rnn','sell_lstm']
    h=hits.loc[hits.policy.eq('constant_1mw')&hits.model.isin(selected)].set_index('model').loc[selected].reset_index()
    fig,ax=plt.subplots(figsize=(10,4.7))
    labels=[s.removeprefix('sell_').replace('_',' ').upper() for s in h.model]
    ax.barh(labels,100*h.daily_hit_ratio,color='#087e78',height=.6)
    for i,r in enumerate(h.itertuples()):ax.text(100*r.daily_hit_ratio+1,i,f'{r.winning_days}/{r.traded_days} = {100*r.daily_hit_ratio:.1f}%',va='center',fontsize=10)
    ax.set(xlim=(0,110),xlabel='Profitable filled trading days (%)',title='2025 daily trading hit ratio, after assumed costs')
    ax.invert_yaxis();ax.spines[['top','right']].set_visible(False)
    hitplot=picture(fig,'strategy_hit_ratios.png')
    residual=pd.read_csv(OUT/'residual_sizing_metrics.csv')
    before=pd.read_csv(PREVIOUS/'sizing_metrics.csv')
    before=before.loc[before.policy.eq('constant_1mw')&before.cost.eq(1)&before.capital.eq(5000000)&before.granularity_mw.eq(.01)]
    after=residual.loc[residual.policy.eq('residual_jump_tail')&residual.cost.eq(1)]
    comparison=before[['model','net_pnl','max_drawdown','worst_day','filled_mwh']].merge(
        after[['model','net_pnl','max_drawdown','worst_day','filled_mwh']],on='model',suffixes=('_constant','_error_jump'))
    comparison.to_csv(OUT/'forecast_error_sizing_comparison.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,model in zip(axes,['sell_random_forest','sell_lightgbm']):
        for root,policy,col in [(PREVIOUS,'constant_1mw','#758397'),(OUT,'residual_jump_tail','#087e78')]:
            f=pd.read_csv(root/f'{model}_{policy}_daily.csv')
            ax.plot(pd.to_datetime(f.delivery_date),f.net_pnl.cumsum(),label=policy,color=col,lw=2)
        ax.set(title=model.replace('_',' '),ylabel='Cumulative net dollars')
        ax.axhline(0,color='black',lw=.5);ax.tick_params(axis='x',rotation=20);ax.grid(alpha=.15)
    axes[0].legend(fontsize=8)
    performance=picture(fig,'forecast_error_jump_sizing.png')
    fits=json.loads((OUT/'residual_parameters.json').read_text())
    parameter_rows=[]
    for model,fit in fits.items():
        row=dict(model=model,training_end=fit['training_end'],training_days=fit['training_days'],**fit['jump'])
        parameter_rows.append(row)
    params=pd.DataFrame(parameter_rows)
    params.to_csv(OUT/'forecast_error_jump_parameters.csv',index=False)
    calibration=pd.read_csv(OUT/'residual_distribution_calibration.csv')
    if 'constant_probability_brier' not in calibration:
        for i,r in calibration.iterrows():
            training=pd.read_csv(paths_for(r.model,2024))
            realized=(training.da_actual-training.rt_price_usd_mwh).groupby(training.delivery_date).mean()
            p=float(realized.gt(1.).mean())
            scores=pd.read_csv(OUT/f'{r.model}_residual_risk_calibration.csv')
            calibration.loc[i,'constant_win_probability_from_2024']=p
            calibration.loc[i,'constant_probability_brier']=float(np.mean((p-scores.actual_fullblock_win.astype(float))**2))
        calibration.to_csv(OUT/'residual_distribution_calibration.csv',index=False)
    p=fits['sell_random_forest']['jump']
    rf=after.loc[after.model.eq('sell_random_forest')].iloc[0]
    rate_table=h[['model','winning_days','traded_days','daily_hit_ratio','winning_hours','filled_hours','filled_hour_hit_ratio','average_winning_day','average_losing_day']].copy()
    for c in ['daily_hit_ratio','filled_hour_hit_ratio']:rate_table[c]=(100*rate_table[c]).map(lambda x:f'{x:.1f}%')
    body='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Hit ratios and mathematical sizing</title><style>body{font:18px/1.55 Arial,sans-serif;max-width:1160px;margin:40px auto;padding:20px;background:#fafaf7;color:#203548}h1{font-size:38px;line-height:1.15}h2{margin-top:42px;font-size:27px}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}td,th{padding:9px;border-bottom:1px solid #d6dfe2;text-align:right}td:first-child,th:first-child{text-align:left}img{max-width:100%;height:auto}.note{border-left:4px solid #ad7932;background:#f4eddf;padding:16px 23px}.math{font:22px/1.7 Georgia,serif;padding:20px;background:#edf3ef}details{margin:20px 0;overflow:auto}summary{cursor:pointer;font-size:20px;font-weight:bold}li{margin:8px 0}a{color:#087e78}.scroll{overflow:auto}</style><h1>Hit ratios and sizing with seasonal jumps</h1><p>Which strategies win frequently? Can a mathematical risk model choose smaller positions before damaging surprises?</p><p class="note">Historical auction research with the common $5m assumed account and $1/MWh assumed cost. No-fill observations do not count as wins or losses. These 2025 dates have already supported model research. The new comparisons are exploratory and do not establish executable profitability.</p><h2>1. Hit ratios measure frequency, not how much money we earn</h2>'''+hitplot+'''<p>Random Forest won on 19 of just 23 filled trading days. LSTM won more often than it lost, but its losses were larger. Sizing generally leaves the hit ratio unchanged when it changes quantities without rejecting trades.</p><div class="scroll">'''+rate_table.to_html(index=False,float_format=lambda x:f'{x:,.2f}')+'''</div><details><summary>All strategies and earlier sizing rules</summary>'''+hits.to_html(index=False,float_format=lambda x:f'{x:,.4f}')+'''</details><h2>2. What the mathematical model contains</h2><div class="math">P(t) = seasonal pattern s(t) + residual X(t)<br>dX = −κX dt + σ dW + Y dN</div><p>P is the daily peak-average DA-minus-RT difference in $/MWh. Seasonality captures annual and weekday patterns. Mean reversion pulls deviations back. Brownian motion describes ordinary random variation. A Poisson process adds occasional positive or negative shocks.</p><p>The solution adds the future seasonal value, the decayed current residual, a normally distributed Brownian contribution, and each jump decayed from its event time. The uncompensated jump mean must be included in the conditional expectation. Exact formulas and units are in the Markdown explainer.</p><h2>3. The fitted parameters are recorded, not invented</h2>'''
    body+=f'''<p>For the Random Forest <b>forecast-error</b> model, fit on 335 days in 2024 and frozen for 2025: mean-reversion κ = <b>{p['kappa_per_day']:.3f}/day</b>, Brownian σ = <b>{p['sigma_per_sqrt_day']:.2f} $/MWh per √day</b>, jump intensity λ = <b>{p['lambda_per_day']:.3f}/day</b>, jump mean = <b>{p['jump_mean']:.2f} $/MWh</b>, jump standard deviation = <b>{p['jump_sd']:.2f} $/MWh</b>. These are daily aggregate-model estimates, not precise measurements of intraday spike decay or physical event frequency.</p>'''
    body+='''<details><summary>All forecast-error parameter fits</summary>'''+params.to_html(index=False,float_format=lambda x:f'{x:,.4f}')+'''</details><h2>4. How this changes quantity</h2><p>The first experiment fits market spread risk using monthly past-only windows, then centers that risk around the unchanged ML forecast. It often cuts good trades too much.</p><p>The second fits <b>actual DART minus the model’s earlier forecast</b> using 2024 forecasts from models trained on 2023. It then simulates the forecast error, including bias and jumps. New 2025 error states enter only after their labels become available.</p><div class="math">Requested MW = $500 ÷ estimated worst-5%-day average loss per 1MW</div><p>The common stress, total reserve, cash lock, 3MW maximum and rounding rules can reduce that request further. A probability-gated version also requires positive estimated net return and a model-implied win probability of at least 60%. That probability needs calibration before it can be trusted.</p>'''+performance+'''<div class="scroll">'''+comparison.to_html(index=False,float_format=lambda x:f'{x:,.2f}')+'''</div>'''
    body+=f'''<p><b>Random Forest example:</b> forecast-error jump sizing earns ${rf.net_pnl:,.2f}, with ${rf.max_drawdown:,.2f} maximum drawdown and ${abs(rf.worst_day):,.2f} worst daily loss. The constant-1MW-requested comparison earns $2,591.26 with $253.86 drawdown and $223.21 worst day. This exchanges profit for lower dollar risk. It does not by itself prove superior risk-adjusted performance or better forecasting.</p>'''
    body+='''<h2>5. Probability calibration is a warning sign</h2><p>The intended 90% interval covers only about 74%–89% of full-block outcomes across these models. Each model’s probability score is worse than simply using the 2024 full-block win frequency. Lower Brier scores are better. These are full-block distribution diagnostics, not the hit rate of the actual partially filled strategy. The probability gate is therefore a research challenger, not a reliable trading-confidence measure.</p>'''+calibration.to_html(index=False,float_format=lambda x:f'{x:,.4f}')+'''<h2>6. Better sizing needs more than a smoother formula</h2><ul><li>Use forecast-error distributions and a tail budget instead of treating all recent volatility as the same risk.</li><li>Condition jump likelihood on available physical stress inputs, then test whether it actually predicts bad periods. The current monthly Poisson intensity does not do this.</li><li>Allow separate decay rates for ordinary variation and spikes. Daily aggregation limits identification of very fast reversals.</li><li>Account for parameter uncertainty and probability calibration before trusting predicted win probabilities.</li><li>Judge sizing against exposure-matched controls, costs, tail losses and committed capital. A high hit ratio alone cannot determine quantity.</li></ul><p>Actual entry quotes, venue quantity limits and daily margin marks remain unverified. Fractional MW quantities are research scenarios. Exact solution, estimation approximation, source-vintage assumptions and rerun commands are in code/reports/model_orchestrations/mathematical_sizing/README.md.</p><p>Research: <a href="https://arxiv.org/abs/1803.03803">Deschatre, Féron &amp; Hoffmann</a>; <a href="https://www.mdpi.com/1996-1073/14/8/2084">Mari &amp; Baldassari</a>; <a href="https://web.stanford.edu/~boyd/papers/kelly.html">Busseti, Ryu &amp; Boyd</a>. These motivate model structure, not an assurance of trading success.</p></html>'''
    from .trading_consensus import insert_report_section
    body = insert_report_section(body)
    p=OUT/'MATHEMATICAL_SIZING_REPORT.html';p.write_text(body)
    print('Saved',p)


if __name__=='__main__':run()
