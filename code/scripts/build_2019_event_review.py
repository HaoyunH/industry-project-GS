"""Reconcile 2019 losses with saved orders and cited historical event evidence.

Read-only analysis of existing backtests. No model, trading rule or PR changes.
"""
from pathlib import Path
import base64,json,re,shutil
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

B=Path(__file__).resolve().parents[2];R=B/'output/trading_physical_history'
OUT=B/'output/trading_2019_event_review';OUT.mkdir(exist_ok=True)
D=B/'presentations/da_rt_review/contract_path'


def main():
    orders=pd.read_parquet(R/'ledgers/rolling_3y/physical_history_weather_2021/lightgbm/hourly_orders.parquet')
    orders=orders.loc[orders.delivery_date.dt.year.eq(2019)].copy()
    daily=pd.read_csv(R/'ledgers/rolling_3y/physical_history_weather_2021/lightgbm/hourly_daily.csv',parse_dates=['delivery_date'])
    daily=daily.loc[daily.delivery_date.dt.year.eq(2019)].copy()
    metrics=pd.read_csv(R/'strategy_metrics.csv');metrics=metrics.loc[metrics.year.eq(2019)&metrics.cost.eq(1)].copy()
    hourly_winners=int(metrics.loc[metrics['style'].eq('hourly'),'net_pnl'].gt(0).sum())
    assert metrics.loc[metrics['style'].eq('daily_average'),'net_pnl'].gt(0).sum()==72
    event=daily.delivery_date.isin(pd.to_datetime(['2019-08-12','2019-08-13']))
    loss=float(daily.loc[event,'net_pnl'].sum());other=float(daily.loc[~event,'net_pnl'].sum())
    assert abs(loss+other-daily.net_pnl.sum())<1e-7
    orders.to_parquet(OUT/'lightgbm_2019_orders.parquet',index=False)
    daily.to_csv(OUT/'lightgbm_2019_daily.csv',index=False)
    metrics.to_csv(OUT/'all_2019_strategy_metrics.csv',index=False)
    key=json.loads((R/'model_grid_design.json').read_text())['input_version']
    alias=json.loads((R/f'models/{key}/2019/rolling_3y/physical_history_weather_2021/MODEL_ALIAS.json').read_text())
    sources=[
      dict(title='ERCOT review of summer 2019',url='https://www.ercot.com/files/docs/2019/10/28/Review_of_ERCOT_Summer_2019_-_PUC_Workshop_-_FINAL_10-8-19.pdf',scope='Retrospective operational report; not a predecision predictor'),
      dict(title='FERC 2019 demand response assessment',url='https://ferc.gov/sites/default/files/2020-04/DR-AM-Report2019_2.pdf',scope='Retrospective explanation of high demand, lower wind, outages and reserve shortages'),
      dict(title='Oncor August 13 conservation announcement and update',url='https://www.oncor.com/content/oncorwww/wire/en/home/newsroom/update-5pm-08-13-19--ercot-returns-to-normal-grid-conditions.html',scope='Contemporaneous event-day notice, updated after event; precise original first-publication time not certified'),
      dict(title='Oncor August 15 conservation announcement and update',url='https://www.oncor.com/content/oncorwww/wire/en/home/newsroom/update-5pm-08-15-19--ercot-returns-to-normal-grid-conditions.html',scope='Event-day notice; not available to prior-morning order decision')]
    result=dict(year=2019,model='Rolling-three-year LightGBM, hourly strategy',net_pnl=float(daily.net_pnl.sum()),
        august12_13_pnl=loss,other_days_pnl=other,profitable_hourly_versions=hourly_winners,total_hourly_versions=100,
        profitable_daily_average_versions=72,total_daily_average_versions=100,
        weather_alias=alias,sources=sources,
        causal_limit='Ledger establishes cashflow attribution. Operational reports explain contemporaneous scarcity, not a formal causal decomposition of every price move. No cited news was inserted into model features.')
    (OUT/'event_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.parse_math':False,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(3,1,figsize=(12,10),gridspec_kw={'height_ratios':[1,1,.8]})
    for ax,day in zip(axes[:2],['2019-08-12','2019-08-13']):
        g=orders.loc[orders.delivery_date.eq(day)].sort_values('hour_ending')
        ax.plot(g.hour_ending,g.predicted_rt,label='RT forecast made previous morning',color='#16806c',lw=2)
        ax.plot(g.hour_ending,g.da_actual,label='DA auction clearing price (revealed later)',color='#226d9f',lw=1.6)
        ax.plot(g.hour_ending,g.rt_price_usd_mwh,label='Realized RT hourly average',color='#b45147',lw=2)
        ax.set_title(day+' · prices for the same delivery hours',loc='left',fontsize=13)
        ax.set_ylabel('Price ($/MWh)');ax.set_xticks(range(7,23));ax.set_xlabel('Hour ending, Central Time');ax.grid(alpha=.15)
    axes[0].legend(fontsize=9)
    z=daily.loc[daily.delivery_date.between('2019-08-01','2019-08-18')]
    axes[2].bar(z.delivery_date.dt.day,z.net_pnl,color=['#b45147' if p<0 else '#16806c' for p in z.net_pnl]);axes[2].axhline(0,color='#7a8992',lw=.7)
    axes[2].set_title('Recorded hourly-strategy daily profit/loss',loc='left',fontsize=13);axes[2].set_xlabel('Delivery day in August 2019');axes[2].set_ylabel('Net profit/loss ($)');axes[2].set_xticks(range(1,19));axes[2].grid(axis='y',alpha=.15)
    fig.suptitle('2019 event attribution: scarcity losses and later recovery',fontsize=15)
    fig.text(.01,.014,'Saved rolling LightGBM hourly strategy, max 1 MW/hour, assumed $1/MWh cost. The 2019 “weather” version aliases physical history.\nForecasts were fixed before the DA auction. Later prices are evaluation outcomes, not inputs to those forecasts.',fontsize=9,color='#52636f')
    fig.tight_layout(rect=(0,.065,1,.96));fig.savefig(D/'2019_loss_events.png',dpi=150);plt.close(fig)
    image=base64.b64encode((D/'2019_loss_events.png').read_bytes()).decode()
    source_links=' · '.join(f'<a href="{x["url"]}">{x["title"]}</a>' for x in sources)
    section=f'''<!-- EVENT_2019_START --><section id="events-2019"><h2>2019 scarcity events and the corrected strategy comparison</h2><p>After correcting a duplicated account loss stop, {hourly_winners} of 100 hourly versions and 72 of 100 daily-average versions made money. The previous all-hourly-loss conclusion was an implementation error. A forecasting model and its trading rule must be assessed together.</p><p>For rolling LightGBM, corrected yearly profit was <b>${daily.net_pnl.sum():,.2f}</b>. August 12–13 still contributed <b>${-loss:,.2f} of losses</b>; all other days combined earned <b>${other:,.2f}</b>.</p><img src="data:image/png;base64,{image}" alt="August 2019 model forecasts, DA and RT prices, and strategy losses"><h3>One actual recorded simulated trade</h3><p>At 9 a.m. Central on August 12, the RT forecast for August 13 hour ending 17 was $156.99/MWh. The submitted sell limit was $157.99. The later DA auction cleared at $2,717.23, filling a 1 MW sell. The delivery hour's RT average was $8,829.05. Net settlement: $2,717.23 − $8,829.05 − $1 = <b>−$6,112.82</b> for that hour. The model did not know either clearing price when it submitted its limit.</p><h3>What the public event record says</h3><p>ERCOT's review describes an exceptionally hot August and emergency conditions. FERC attributes August 13 and 15 reserve shortages to high demand, reduced wind and thermal outages, with reserve levels below 2,300 MW. Oncor published conservation notices on those days. These sources explain the setting; they are not proof that a specific feature would have prevented the trade.</p><p>{source_links}</p><h3>The important missing input in this historical test</h3><p>The richer price version only becomes weather-trainable in 2023. Its 2019 forecast explicitly reuses the physical-history model. That version has seasonal physical forecasts and 49-day-old measured physical history, but no original delivery-weather forecast, current outage feed or live reserve signal. The loss therefore does not test a weather-informed 2019 model.</p><p>Event-day alerts cannot be inserted into the prior morning's decision. An intraday model could use a verified earlier release, but first-publication timestamps must be established; updated news pages are not sufficient. News sentiment is not currently an input.</p><p class="small">This is an attribution of existing simulated DA/RT cashflows, not a futures quote/fill backtest. Current historical archives may contain revisions. The correction removes the unintended standalone $100,000-account stop before the shared $10m account. Forecasts, validation thresholds and daily-average results are unchanged; later hourly trades and PnL are corrected. Historical claims based on the earlier hourly ledgers are superseded.</p><p><a href="2019_event_audit.json">Event and source audit</a> · <a href="2019_lightgbm_daily.csv">Recorded daily cashflows</a> · <a href="all_2019_strategy_metrics.csv">Every 2019 strategy result</a></p></section><!-- EVENT_2019_END -->'''
    page=D/'CONTRACT_VALUE_EVERY_15_MINUTES.html';html=page.read_text();html=re.sub(r'<!-- EVENT_2019_START -->.*?<!-- EVENT_2019_END -->','',html,flags=re.S);assert '<script>const images=' in html;page.write_text(html.replace('<script>const images=',section+'<script>const images='))
    for src,dst in [('event_audit.json','2019_event_audit.json'),('lightgbm_2019_daily.csv','2019_lightgbm_daily.csv'),('all_2019_strategy_metrics.csv','all_2019_strategy_metrics.csv')]:shutil.copyfile(OUT/src,D/dst)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
