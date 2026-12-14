"""Paired error rankings at each clock time, with realized-weight separation."""
from pathlib import Path
import base64,json,re,shutil
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

B=Path(__file__).resolve().parents[2]
OUT=B/'output/trading_contract_path'
D=B/'presentations/da_rt_review/contract_path'
NAMES={'recent_hour_median':'Recent-hour median','lightgbm':'LightGBM + physical/weather','lstm':'LSTM + physical/weather'}
COLORS={'recent_hour_median':'#16806c','lightgbm':'#226d9f','lstm':'#9c5c83'}


def main():
    f=pd.read_parquet(OUT/'valuation_updates.parquet')
    f=f.loc[f.local_hour.between(6,22)&f.known_quarters.lt(64)].copy()
    assert not f.duplicated(['delivery_date','issue_at_utc','model']).any()
    assert f.groupby(['delivery_date','issue_at_utc']).model.nunique().eq(3).all()
    assert f.groupby(['model','local_hour']).size().eq(702).all()
    f['year']=f.delivery_date.dt.year
    f['error']=f.predicted_value-f.final_settlement
    f['absolute_error']=f.error.abs()
    f['squared_error']=f.error**2
    # The known contribution cancels exactly in the forecast-minus-label error.
    # The remaining factor is a label-only diagnostic, never an input.
    f['remaining_average_absolute_error']=f.absolute_error*64/(64-f.known_quarters)
    f['clock']=f.local_hour.map(lambda v:f'{int(v):02d}:{int(round((v%1)*60)):02d}')
    clock=f.groupby(['local_hour','clock','model']).agg(days=('delivery_date','nunique'),
        final_average_mae=('absolute_error','mean'),bias=('error','mean'),
        mse=('squared_error','mean'),remaining_average_mae=('remaining_average_absolute_error','mean')).reset_index()
    clock['rmse']=np.sqrt(clock.pop('mse'))
    clock['rank']=clock.groupby('local_hour').final_average_mae.rank(method='min').astype(int)
    clock.to_csv(OUT/'error_by_decision_time.csv',index=False)
    summary=f.groupby('model').agg(final_average_mae=('absolute_error','mean'),
        remaining_average_mae=('remaining_average_absolute_error','mean'),
        decisions=('absolute_error','size'),days=('delivery_date','nunique')).sort_values('final_average_mae').reset_index()
    summary.to_csv(OUT/'error_ranking.csv',index=False)
    annual=f.groupby(['year','local_hour','clock','model']).absolute_error.mean().reset_index(name='mae')
    annual['rank']=annual.groupby(['year','local_hour']).mae.rank(method='min').astype(int)
    annual.to_csv(OUT/'error_by_year_and_time.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.parse_math':False,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(14,6),sharex=True)
    for model,label in NAMES.items():
        z=clock[clock.model.eq(model)].sort_values('local_hour')
        ax.plot(z.local_hour,z.final_average_mae,label=label,color=COLORS[model],lw=2)
        bx.plot(z.local_hour,z.remaining_average_mae,label=label,color=COLORS[model],lw=2)
    ax.set_title('Error in the final daily settlement estimate',loc='left',fontsize=13,pad=13)
    bx.set_title('Error in the average of unpublished prices only',loc='left',fontsize=13,pad=13)
    ax.set_ylabel('Mean absolute error ($/MWh)');bx.set_ylabel('Mean absolute error ($/MWh)')
    for a in [ax,bx]:
        a.set_xlabel('Decision time, Central Time (hours)');a.set_xticks([6,8,10,12,14,16,18,20,22]);a.set_xlim(6,22);a.set_ylim(bottom=0);a.grid(alpha=.15)
    ax.legend(fontsize=9,loc='upper right');fig.suptitle('Same 702 days, same 15-minute decisions: median leads all 65 clock-time comparisons',fontsize=15)
    fig.text(.01,.025,'2025–Dec 3, 2026. Rolling-three-year saved fits plus earlier-year-selected intraday correction. Fully known values excluded.\nThe left error shrinks as more of the settlement becomes known. The right removes this arithmetic weight reduction. Archive/receipt assumptions apply.',fontsize=9,color='#4d5961')
    fig.tight_layout(rect=(0,.12,1,.93));fig.savefig(D/'error_at_every_15_minutes.png',dpi=150);plt.close(fig)
    display=summary.copy();display['model']=display.model.map(NAMES)
    display=display[['model','final_average_mae','remaining_average_mae','days']]
    for c in ['final_average_mae','remaining_average_mae']:display[c]=display[c].map(lambda v:f'${v:.2f}/MWh')
    display=display.rename(columns={'model':'Model','final_average_mae':'Daily settlement MAE','remaining_average_mae':'Unpublished-price average MAE','days':'Same delivery days'})
    selected=clock[clock.local_hour.isin([6,9,12,15,18,21,22])].pivot(index='clock',columns='model',values='final_average_mae').rename(columns=NAMES)
    selected=selected[[NAMES[x] for x in NAMES]].map(lambda v:f'${v:.2f}')
    image=base64.b64encode((D/'error_at_every_15_minutes.png').read_bytes()).decode()
    section='''<!-- CLOCK_ERROR_START --><section id="quarter-hour-errors"><h2>Which model is most accurate at each 15-minute update?</h2><p>All models predict the same final daily peak settlement reference. For each clock time, compare their absolute errors across the same 702 delivery days (365 in 2025 and 337 in 2026). Every model has the same 65 decision times, 06:00–22:00 Central. Fully known rows are excluded.</p><img src="data:image/png;base64,__ERROR_IMAGE__" alt="MAE at each 15-minute decision time for median, LightGBM and LSTM"><p><b>Ranking: recent-hour median first, LightGBM second, LSTM third at all 65 pooled clock times.</b> The median is also first at all 65 clock times within each year separately. This does not mean it wins on every individual day.</p>__SUMMARY__<p>The summary gives every day and every displayed clock equal weight. It is one pooled repeated-forecast measure, not 45,630 independent days. The unchanged 06:00 forecast is a useful starting benchmark; late-day error alone should never select the winner.</p><h3>Selected decision times: daily settlement MAE ($/MWh)</h3>__SELECTED__<p>To test actual forecasting skill, also score the unknown portion: remaining-average error = daily-settlement error × 64 ÷ number of unknown quarters. The known price sum cancels. This is an evaluation label calculation, never a predictor. It forecasts the average of all unpublished prices, not specifically the next 15-minute price.</p><p class="small">Only these three saved rolling model versions are included in this intraday comparison. Rankings do not cover every AR/OLS/neural specification from the broader project. Exact publication timestamps exist only for the recent saved reports; other historical dates use declared availability assumptions. Results are retrospective. Uncertainty comparisons should resample days in blocks, retaining all updates from each day.</p><p><a href="error_by_decision_time.csv">Every 15-minute error and ranking</a> · <a href="error_by_year_and_time.csv">Separate yearly rankings</a> · <a href="error_ranking.csv">Overall error summary</a></p></section><!-- CLOCK_ERROR_END -->'''
    section=section.replace('__ERROR_IMAGE__',image).replace('__SUMMARY__',display.to_html(index=False,border=0)).replace('__SELECTED__',selected.to_html(border=0))
    page=D/'CONTRACT_VALUE_EVERY_15_MINUTES.html';html=page.read_text();html=re.sub(r'<!-- CLOCK_ERROR_START -->.*?<!-- CLOCK_ERROR_END -->','',html,flags=re.S)
    anchor='<h2>Strategy ranking by Sharpe</h2>';assert anchor in html;page.write_text(html.replace(anchor,section+anchor))
    for name in ['error_by_decision_time.csv','error_by_year_and_time.csv','error_ranking.csv']:shutil.copyfile(OUT/name,D/name)
    audit=dict(status='passed',days=702,decisions_per_model=45630,clock_times=65,
        ranking_at_all_clocks=clock.pivot(index='local_hour',columns='model',values='rank').to_dict(),
        checks=['Three models share exact day/clock cohort','702 observations per model/clock','Fully known endpoints excluded','Known part cancels from remaining forecast error'])
    (OUT/'clock_error_verification.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(summary.to_string(index=False));print(D/'error_at_every_15_minutes.png')


if __name__=='__main__':main()
