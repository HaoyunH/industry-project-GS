"""Show saved prior-morning models converging to daily RT peak settlement."""
from pathlib import Path
import base64, json, shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from powerforecast.trading_contract_path import valuation_arrays, revised_value

B=Path(__file__).resolve().parents[2]
R=B/'output/trading_physical_history'
OUT=B/'output/trading_contract_path';OUT.mkdir(exist_ok=True)
D=B/'presentations/da_rt_review/contract_path';D.mkdir(exist_ok=True)
TZ='America/Chicago'
MODELS={'recent_hour_median':('prices_calendar','Recent-hour median','#16806c'),
        'lightgbm':('physical_history_weather_2021','LightGBM + physical/weather','#226d9f'),
        'lstm':('physical_history_weather_2021','LSTM + physical/weather','#9c5c83')}


def sources():
    parts=[pd.read_parquet(B/f'output/rt15/prices_{y}.parquet') for y in [2024,2025]]
    latest=pd.read_parquet(B/'output/trading_latest/rt_source_prices.parquet')
    parts.append(latest[['delivery_start_utc','price']])
    prices=pd.concat(parts).drop_duplicates('delivery_start_utc',keep='last').set_index('delivery_start_utc').price.sort_index()
    manifest=json.loads((B/'output/trading_latest/source_manifest.json').read_text())
    ids={str(s['document']['DocID']) for s in manifest['sources'] if s['kind']=='rt' and s['role'].startswith('original')}
    published=latest.loc[latest.document_id.astype(str).isin(ids)].set_index('delivery_start_utc').published_at_utc
    return prices,published


def days(frame,prices,published):
    for day,g in frame.loc[frame.hour_ending.between(7,22)].groupby('delivery_date'):
        g=g.sort_values('delivery_start_utc')
        if len(g)!=16:continue
        quarter=pd.date_range(g.delivery_start_utc.min(),periods=64,freq='15min')
        actual=prices.reindex(quarter).to_numpy();base=np.repeat(g.predicted_rt.to_numpy(),4)
        if not np.isfinite(actual).all() or not np.isfinite(base).all():continue
        # One decision each quarter-hour. Before 06:00 all components remain forecast.
        start=pd.Timestamp(day).tz_localize(TZ)
        clocks=pd.date_range(start,start+pd.Timedelta(days=1),freq='15min',inclusive='left').tz_convert('UTC')
        availability=quarter+pd.Timedelta(minutes=30)  # interval end + assumed 15m archive delay
        pub=published.reindex(quarter);exact=pub.notna().to_numpy()
        values=availability.asi8.copy()
        values[exact]=(pd.DatetimeIndex(pub[exact])+pd.Timedelta(minutes=2)).asi8
        availability=pd.DatetimeIndex(values,tz='UTC')
        assert g.issue_at_utc.max() <= clocks.min()
        state=valuation_arrays(base,actual,quarter,availability,clocks)
        yield day,clocks,state,int(exact.sum()),g.issue_at_utc.iloc[0]


def main():
    key=json.loads((R/'model_grid_design.json').read_text())['input_version']
    prices,published=sources();records=[];selection=[];summaries=[]
    for year in [2025,2026]:
        for model,(group,label,color) in MODELS.items():
            path=R/f'models/{key}/{year}/rolling_3y/{group}/predictions.parquet'
            p=pd.read_parquet(path,filters=[('model','==',model)])
            validation=list(days(p[p.split.eq('validation')],prices,published))
            choices=[]
            for coef in [0.,.25,.5,1.]:
                for half in ([4] if coef==0 else [2,4,8]):
                    errors=[]
                    for _,clock,s,_,_ in validation:
                        mask=(clock.tz_convert(TZ).hour>=6)&(s['count']<64)
                        errors.extend(abs(revised_value(s,coef,half)[mask]-s['final']))
                    choices.append((float(np.mean(errors)),coef,half))
            error,coef,half=min(choices,key=lambda v:(v[0],v[1],v[2]))
            selection.append(dict(year=year,model=model,coefficient=coef,half_life_quarters=half,
                                  validation_mae=error,validation_days=len(validation)))
            for day,clock,s,exact,issued in days(p[p.split.eq('test')],prices,published):
                revised=revised_value(s,coef,half)
                assert np.allclose(revised[s['count']==64],s['final'])
                local=clock.tz_convert(TZ)
                f=pd.DataFrame(dict(delivery_date=day,model=model,issue_at_utc=clock,
                    prior_model_issue=issued,local_hour=local.hour+local.minute/60,
                    known_quarters=s['count'],total_quarters=64,
                    final_settlement=s['final'],predicted_value=revised,
                    published_replacement=s['replacement'],published_average=s['observed'],
                    frozen_prediction=float(s['base'].mean()),exact_publication_quarters=exact))
                records.append(f)
            print('Built',year,model,'revision',coef,half,flush=True)
    f=pd.concat(records,ignore_index=True);f.to_parquet(OUT/'valuation_updates.parquet',index=False)
    pd.DataFrame(selection).to_csv(OUT/'validation_selected_updates.csv',index=False)
    for (model,year),g in f.groupby(['model',f.delivery_date.dt.year]):
        for stage,lo,hi in [('0–25% published',0,16),('25–50% published',16,32),('50–75% published',32,48),('75–99% published',48,64)]:
            z=g[g.local_hour.ge(6)&g.known_quarters.ge(lo)&g.known_quarters.lt(hi)]
            summaries.append(dict(model=model,year=int(year),stage=stage,decisions=len(z),
                final_average_mae=float((z.predicted_value-z.final_settlement).abs().mean())))
    pd.DataFrame(summaries).to_csv(OUT/'forecast_metrics.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.parse_math':False,
                         'axes.spines.top':False,'axes.spines.right':False})
    selected=['2026-01-24','2026-01-25','2026-01-26','2026-01-27',
              '2026-11-29','2026-11-30','2026-12-01','2026-12-02','2026-12-03']
    assets={}
    for day in selected:
        z=f[f.delivery_date.eq(pd.Timestamp(day))]
        if z.empty:continue
        fig,(ax,bx)=plt.subplots(2,1,figsize=(13,7.2),sharex=True,gridspec_kw={'height_ratios':[3,1]})
        for model,(_,label,color) in MODELS.items():
            g=z[z.model.eq(model)];ax.plot(g.local_hour,g.predicted_value,label=label,color=color,lw=1.8)
        g=z[z.model.eq('recent_hour_median')];final=g.final_settlement.iloc[0]
        ax.axhline(final,color='#202c36',ls='--',lw=1.6,label=f'Final settlement reference: ${final:.2f}/MWh')
        ax.plot(g.local_hour,g.published_average,color='#a8afb5',lw=1.3,ls=':',label='Average of published peak prices so far')
        ax.set_ylabel('Daily peak-average estimate ($/MWh)');ax.set_title(f'Daily contract {day}: updated every 15 minutes',loc='left',fontsize=16,pad=15)
        ax.legend(loc='best',fontsize=9,ncol=2);ax.grid(alpha=.15)
        bx.step(g.local_hour,100*g.known_quarters/64,where='post',color='#697b89');bx.set_ylabel('Published share (%)');bx.set_xlabel('Decision time, Central Time (hours)')
        bx.set_ylim(-3,103);bx.set_xticks([0,3,6,9,12,15,18,21,24]);bx.set_xlim(0,24);bx.grid(alpha=.15)
        exact=int(g.exact_publication_quarters.iloc[0]);timing='Recorded original publication + 2-minute assumed receipt' if exact==64 else 'Historical archive: interval end + 15-minute assumed availability'
        fig.text(.01,.018,f'{timing}. Fully known endpoint is arithmetic, not a successful forecast.\nRemaining-price revision chosen on the earlier validation year. Final line is hindsight reference, not a futures quote.',fontsize=9,color='#4d5961')
        fig.tight_layout(rect=(0,.085,1,1));name=f'contract_{day}.png';fig.savefig(D/name,dpi=150);plt.close(fig)
        assets[day]=base64.b64encode((D/name).read_bytes()).decode()
    # Daily contracts stay separate; the displayed current-day series rolls at local midnight.
    roll=f[f.delivery_date.between('2026-12-01','2026-12-03')];fig,ax=plt.subplots(figsize=(14,6.7))
    for model,(_,label,color) in MODELS.items():
        g=roll[roll.model.eq(model)].sort_values('issue_at_utc');t=(g.issue_at_utc-pd.Timestamp('2026-12-01',tz=TZ)).dt.total_seconds()/3600
        ax.plot(t,g.predicted_value,color=color,lw=1.7,label=label)
    g=roll[roll.model.eq('recent_hour_median')].sort_values('issue_at_utc');t=(g.issue_at_utc-pd.Timestamp('2026-12-01',tz=TZ)).dt.total_seconds()/3600
    ax.step(t,g.final_settlement,color='#202c36',ls='--',where='post',label='Final settlement of displayed daily contract (hindsight)')
    for x in [24,48]:ax.axvline(x,color='#8b959c',ls=':',lw=1);ax.text(x+.6,ax.get_ylim()[1],'Switch displayed contract',va='top',fontsize=9)
    ax.set_xticks(range(0,73,6));ax.set_xlim(0,72);ax.set_xlabel('Hours from Dec 1, 2026 00:00 Central');ax.set_ylabel('Daily peak-average estimate ($/MWh)')
    ax.set_title('Three separate daily contracts: the estimate updates every 15 minutes',loc='left',fontsize=15,pad=16);ax.legend(loc='best',fontsize=9);ax.grid(alpha=.15)
    fig.text(.01,.02,'Switches at local midnight are a display convention, not ICE expiry or a trade. Each contract uses only its own 06:00–22:00 delivery prices.\nSources: saved prior-morning model forecasts and ERCOT North Hub SPPs. Original publication timestamps + assumed 2-minute receipt on these three days.',fontsize=9)
    fig.tight_layout(rect=(0,.1,1,1));fig.savefig(D/'three_daily_contracts.png',dpi=150);plt.close(fig)
    rollimg=base64.b64encode((D/'three_daily_contracts.png').read_bytes()).decode()
    ranking=pd.read_csv(R/'sharpe_rankings_2013_onward.csv').head(10)
    ranking=ranking[['model','group','window','style','net_pnl','sharpe_active_daily_annualized','sharpe_hac7_annualized']].copy()
    for c in ['net_pnl','sharpe_active_daily_annualized','sharpe_hac7_annualized']:ranking[c]=ranking[c].map(lambda x:f'{x:,.2f}')
    ranking['model']=ranking.model.replace({'lightgbm':'LightGBM','elastic_net':'Elastic net','ridge':'Ridge','ols':'OLS','recent_hour_median':'Recent-hour median','combined_mean':'Mean combination','combined_median':'Median combination'})
    ranking['group']=ranking.group.replace({'physical_history_weather_2021':'Physical history + available weather','physical_seasonal_history':'Physical forecasts + history','physical_seasonal':'Seasonal physical forecasts','prices_calendar':'Prices and calendar'})
    ranking['window']=ranking.window.replace({'rolling_3y':'Rolling 3 years','expanding':'Expanding'})
    ranking['style']=ranking['style'].replace({'hourly':'Hourly direction + limits','daily_average':'Daily-average quotes'})
    ranking=ranking.rename(columns={'model':'Model','group':'Inputs','window':'Training','style':'Strategy','net_pnl':'Profit ($)','sharpe_active_daily_annualized':'Sharpe','sharpe_hac7_annualized':'Adjusted Sharpe'})

    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Daily contract valuation, every 15 minutes</title><style>body{font:17px/1.55 system-ui;color:#223440;background:#f5f7f8;max-width:1300px;margin:40px auto;padding:0 24px}h1{font-size:34px;line-height:1.2}h2{margin-top:44px}img{width:100%;background:white}select{font:inherit;padding:8px;margin:8px 0}p{max-width:1050px}.small{font-size:14px;color:#596b78}table{border-collapse:collapse;font-size:14px;background:white;width:100%}td,th{padding:9px;text-align:left;border-bottom:1px solid #dbe1e5}a{color:#226d9f}.formula{padding:18px;background:#e7eff3;font-weight:600}</style><h1>One daily contract. A new estimate every 15 minutes.</h1><p>We estimate the final ERCOT North Hub peak settlement average, combining published prices with forecasts for prices not yet known. The peak covers 06:00–22:00 Central: 64 quarter-hours.</p><p class="formula">Updated value = (sum of published peak prices + sum of predicted unknown peak prices) ÷ 64</p><h2>A single contract through its delivery day</h2><label>Delivery day <select id="day">__OPTIONS__</select></label><img id="chart" alt="Predicted daily contract settlement versus final settlement, updated every 15 minutes"><p class="small">Dates are illustrative examples selected after the fact to show quiet and volatile conditions; they are not a selected trading sample. January uses an assumed publication delay. Late-November/December examples have original report publication timestamps.</p><h2>Switching to the next day's contract</h2><img src="data:image/png;base64,__ROLL__" alt="Three daily contract valuation paths and final settlement references"><h2>Read the chart correctly</h2><p>The dark dashed line is the eventual settlement average. It is visible only in hindsight. Colored lines are our estimates at that decision time. The grey dotted line is the average of published peak prices so far; it does not describe the remaining hours.</p><p>Before delivery, all prices are forecasts. During delivery, only published observations enter the known part. Once all 64 prices are available, the calculation mechanically equals the reference. This endpoint is excluded from forecast-error metrics.</p><p>The model curves start from saved previous-morning forecasts. They are not neural networks retrained every 15 minutes. An earlier-year validation selects a small correction that carries the latest published forecast error into unknown quarters and fades with horizon. The median has the same chance to use this correction. No future price enters the live estimate.</p><p class="small">These are rolling-three-year saved model fits. LightGBM/LSTM use the physical-history/weather input version; the recent-hour median is price-only. Original timestamps are used where saved, with an assumed 2-minute polling allowance; elsewhere availability is assumed 15 minutes after interval end. Revised historical prices may differ from original releases. These are settlement-reference estimates, not observed futures quotes, executable bids or trading profits. Contract switches in the plot are not exchange expiry rules.</p><h2>Strategy ranking by Sharpe</h2><p>Separate previous-morning DA/RT auction strategies, 2013–Dec 3, 2026; assumed $1/MWh cost. Ranked by conventional daily-PnL Sharpe, annualized using 365 days and including idle days. HAC7 also allows for profits clustering across nearby days. These are retrospective alternatives, not one combined portfolio.</p>__RANK__<p><a href="forecast_metrics.csv">Quarter-hour valuation errors by stage</a> · <a href="validation_selected_updates.csv">Earlier-year revision choices</a> · <a href="sharpe_rankings_2013_onward.csv">Full Sharpe ranking</a></p><script>const images=__IMAGES__;const day=document.getElementById('day');function draw(){document.getElementById('chart').src='data:image/png;base64,'+images[day.value]}day.value='2026-12-02';day.onchange=draw;draw();</script></html>'''
    options=''.join(f'<option>{d}</option>' for d in assets)
    page=page.replace('__OPTIONS__',options).replace('__ROLL__',rollimg).replace('__RANK__',ranking.to_html(index=False,border=0)).replace('__IMAGES__',json.dumps(assets))
    (D/'CONTRACT_VALUE_EVERY_15_MINUTES.html').write_text(page)
    for p in [OUT/'forecast_metrics.csv',OUT/'validation_selected_updates.csv',R/'sharpe_rankings_2013_onward.csv']:shutil.copyfile(p,D/p.name)
    audit=dict(models=list(MODELS),decision_frequency='15 minutes',tests='2025 and 2026 through Dec3',training_window='Rolling 3 years; saved prior-morning models',
        model_update='Latest published price error, decaying over unknown quarters; coefficients selected on earlier validation year only',
        clock='Original publication +2m assumed receipt where saved; else interval end +15m assumed archive availability',
        terminal='Fully published arithmetic identity; excluded from forecast scores',rows=len(f),
        limitation='Revised historical archives, not certified original receipt tape. No futures quotes or fills.',
        source='output/trading_physical_history, output/rt15, output/trading_latest')
    (OUT/'contract.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(D/'CONTRACT_VALUE_EVERY_15_MINUTES.html')


if __name__=='__main__':
    main()
    from build_contract_error_comparison import main as compare_errors
    compare_errors()
    from build_2019_event_review import main as review_events
    review_events()
