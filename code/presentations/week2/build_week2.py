"""Rebuild the Week 2 HTML using the original template and current results."""
import base64, hashlib, html, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
R=ROOT/'reports/regional_sum'
A=OUT/'concise_assets'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'svg.fonttype':'none','font.size':22,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})

def uri(path):
    return 'data:image/'+('svg+xml' if path.suffix=='.svg' else 'png')+';base64,'+base64.b64encode(path.read_bytes()).decode()

def bars(name,labels,values,colors):
    fig,ax=plt.subplots(figsize=(12,4.8),layout='constrained');fig.patch.set_facecolor('#f7f6f1');ax.set_facecolor('#f7f6f1')
    ax.barh(labels,values,color=colors,height=.53);ax.invert_yaxis();ax.set_xlim(0,max(values)*1.19);ax.tick_params(axis='y',length=0,pad=12)
    ax.set_xlabel('Mean absolute error · USD/MWh',labelpad=14,fontsize=21);ax.xaxis.grid(True,alpha=.16);ax.set_axisbelow(True)
    for i,v in enumerate(values):ax.text(v+max(values)*.025,i,f'{v:.2f}',va='center',fontsize=24,fontweight='bold',color='#173749')
    path=A/(name+'.svg');fig.savefig(path);plt.close(fig)
    return '<img class="chart" src="'+uri(path)+'">'

def table(headers,rows):
    return '<table><thead><tr>'+''.join('<th>'+h+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table>'

def bullets(items):return '<ul>'+''.join('<li>'+x+'</li>' for x in items)+'</ul>'
def takeaway(text):return '<p class="takeaway">'+text+'</p>'
slides=json.loads((OUT/'template_sections.json').read_text(encoding='utf-8'));last=slides.pop()
for s in slides:s['notes']='Historical research reconstruction. ERCOT-issued renewable vintage benchmarking remains separate from these own-forecast scores.'
price_math=slides.pop(2)
price_math['title']='Mathematical models for price forecasting'
slides[1]['body']=slides[1]['body'].replace('locked 2026 DA test','2026 DA historical evaluation')
def add(title,body,foot='',notes=''):slides.append(dict(title=title,body=body,foot=foot,notes=notes))

add('Load forecasts · Regional sum or system total',
    '<div class="two"><div><h2>Eight regional forecasts</h2><p>Fit one LightGBM for each region’s hourly load. Add the eight forecasts to obtain system demand.</p><p><b>L̂<sub>system</sub> = Σ L̂<sub>region</sub></b></p></div>'
    '<div><h2>One system forecast</h2><p>Fit one LightGBM directly to ERCOT’s total hourly load. It learns the aggregate pattern without separate regional predictions.</p><p><b>L̂<sub>system</sub> = f(X)</b></p></div></div>'
    +takeaway('Regional models capture different local load patterns. Their sum is the load input to the DA / RT models.'),
    'History: latest published annual means matched by month, weekday and hour; no current-hour actuals.',
    'Each regional LightGBM uses calendar/weather and eight historical profiles: month × weekday × hour means from the latest complete annual archive available before issue, with a 24h collection buffer. All training labels must be published before the first issue of the fold. Annual mean normalization and growth projections use admitted training years only. No same-delivery actuals or storage enter predictors. Current annual objects do not independently certify original historical revisions. Sources: reports/regional_history/load_audit.json and load_inputs/audit.json.')

load=pd.read_csv(ROOT/'reports/regional_history/load_metrics.csv')
def load_mae(year,target,version):return float(load.loc[load.year.eq(year)&load.target.eq(target)&load.version.eq(version),'mae'].iloc[0])
rows=[]
for year in [2024,2025]:
    for target,label in [('system_load','Direct system forecast'),('bottom_up_system_load','Sum of eight forecasts')]:
        rows.append([year,label,f'{load_mae(year,target,"without_regions"):,.2f}',f'{load_mae(year,target,"with_regions"):,.2f}'])
gain=100*(1-load_mae(2025,'bottom_up_system_load','with_regions')/load_mae(2025,'bottom_up_system_load','without_regions'))
add('System load · MAE before and after regional history',table(['Year','Forecast method','Before · MW','After · MW'],rows)
    +takeaway(f'2025: regional aggregation reaches 1,795.36 MW MAE, a {gain:.1f}% reduction with historical regional features.'),
    'Matched evaluation: 8,040 hours in 2024; 7,992 in 2025. Lower MAE is better.',
    'Only the eight regional history profiles differ between before and after. Weather, calendar, training/evaluation rows, model parameters and annual growth estimates are matched. System MAE uses errors of the hourly sum, not the sum of regional MAEs. Source: reports/regional_history/load_metrics.csv.')
zones=[('coast','Coast'),('east','East'),('far_west','Far West'),('north','North'),('north_central','North Central'),('southern','Southern'),('south_central','South Central'),('west','West')]
rows=[[label,f'{load_mae(2025,z,"without_regions"):,.2f}',f'{load_mae(2025,z,"with_regions"):,.2f}'] for z,label in zones]
add('Eight regional load forecasts · 2025 MAE',table(['Region','Before history · MW','After history · MW'],rows)
    +takeaway('MAE falls in all eight regions; North Central has the largest reduction in MW.'),
    '7,992 matched development hours. Regional MAEs cannot be added to obtain the system MAE.',
    'Source: reports/regional_history/load_metrics.csv. Regional errors can offset when forecasts are summed; MW errors also reflect differences in regional size.')

slides.append(price_math)

da=pd.concat([pd.read_csv(R/'da/metrics.csv'),pd.read_csv(R/'da/neural_metrics.csv')]);m=da.loc[da.year.eq(2025)].set_index('model')
chart=bars('ols_versions',['Median reference','Seasonality only','+ Weather and gas','+ Forecast power'],[m.loc[k,'mae'] for k in ['weekday_hour_median','seasonal_ols_asinh','weather_gas_ols_asinh','physical_ols_asinh']],['#8a9695','#789a9a','#789a9a','#237e7a'])
add('Version 2 · Add economic and physical inputs','<div class="plot-text"><div>'+chart+'</div><div><h2>Price forecast inputs</h2>'
    +bullets(['Weather: forecast heating and cooling demand.','Fuel: a historical gas-price proxy.','Power: predicted load, wind and solar; net load = load − wind − solar.'])+'</div></div>'
    +takeaway(f'The physical OLS reaches {m.loc["physical_ols_asinh","mae"]:.2f} $/MWh MAE in 2025.'),
    'Matched 2025 development: 7,992 hours; transformed-price OLS. Own power forecasts; not ERCOT-issued vintages.',
    'Source: reports/regional_sum/da/metrics.csv. Inputs use historical out-of-sample forecasts, HDD/CDD weather, published regional history and the historical gas proxy. No storage or same-delivery actual quantities. DA is a historical research reference.')
specs=[('Median reference','Same weekday/hour lookup','weekday_hour_median'),('LightGBM','Small trees learn thresholds and interactions','physical_lightgbm'),('MLP','A neural network combines inputs through nonlinear layers','physical_MLP'),('LSTM','A neural network learns across the hourly feature curve','physical_LSTM')]
add('Version 3 · Learn nonlinear relationships',table(['Model','Plain-language description','2025 MAE'],[[label,text,f'{m.loc[key,"mae"]:.2f}'] for label,text,key in specs])
    +takeaway('MLP has the lowest MAE among these nonlinear models; complexity alone does not guarantee improvement.'),
    'Same 7,992 development hours and physical information set. MAE is in $/MWh; lower is better.',
    'Sources: reports/regional_sum/da/metrics.csv and neural_metrics.csv. Fixed seed and training budget; train-only scaling. Native 23/24/25-hour LSTM curves with padding masks; no past-price channel. Transformed OLS is on the preceding slide.')

p=pd.concat([pd.read_csv(R/'da/hourly_predictions.csv'),pd.read_csv(R/'da/neural_predictions.csv')]);time=pd.to_datetime(p.delivery_start_utc,utc=True)
p=p.loc[time.between(pd.Timestamp('2025-07-01T05:00Z'),pd.Timestamp('2025-08-01T05:00Z'),inclusive='left')];series={}
for key in ['physical_MLP','weekday_hour_median']:
    g=p.loc[p.model.eq(key)].sort_values('delivery_start_utc')
    series[key]=[[int(pd.Timestamp(r.delivery_start_utc).timestamp()*1000),r.actual,r.prediction] for r in g.itertuples()]
add('MLP · Predicted day-ahead price curve','<div class="curve-controls"><button data-window="day">Day · 24h</button><button class="chosen" data-window="week">Week · 168h</button><button data-window="month">Month · 744h</button></div><div id="curve"></div>'
    +takeaway('Compare the daily shape, repeated patterns and missed price peaks.'),
    'July 2025 development. Forecasts are issued at 09:00 Central the previous day; curves concatenate daily forecasts.',
    'Current North Hub DA actuals, MLP and median. Day July15; week July14–20; month July. Physical elapsed hours; missing hours stay gaps. Sources: reports/regional_sum/da/neural_predictions.csv and hourly_predictions.csv.')

f=pd.read_csv(R/'da/final2026_metrics.csv').set_index('model');order=['weekday_hour_median','physical_ols_asinh','physical_lightgbm','physical_MLP','physical_LSTM']
chart=bars('locked_test',['Median reference','Seasonal + physical OLS','LightGBM','MLP','LSTM'],[f.loc[k,'mae'] for k in order],['#8a9695','#8a9695','#237e7a','#789a9a','#237e7a'])
gain=100*(1-f.loc['physical_LSTM','mae']/f.loc['weekday_hour_median','mae'])
add('Day-ahead prices · 2026 historical evaluation','<div class="plot-text"><div>'+chart+'</div><div><h2>What we learned</h2>'
    +bullets([f'LSTM MAE is {gain:.1f}% lower than the median on this month.','LSTM has the lowest point error here.','OLS still needs improvement.'])+'</div></div>',
    '720 hours · Sep 21–Oct 20, 2026 · One season only. Historical replay; DA includes the research gas proxy.',
    'Source: reports/regional_sum/da/final2026_metrics.csv. This previously inspected period is not a fresh untouched holdout. Intervals use preceding 2025 out-of-sample residuals. No all-season or profitability claim.')

import shap
v=pd.read_csv(R/'shap/physical_physical_MLP/values.csv');names=[c.removeprefix('shap_') for c in v if c.startswith('shap_')]
short=[n.replace('Calendar seasonality','Seasonality').replace('Henry Hub gas vintage','Gas proxy').replace('Published regional history','Regional history').replace('Forecast ','') for n in names]
ex=shap.Explanation(values=v[['shap_'+n for n in names]].to_numpy(),data=v[['feature_'+n for n in names]].to_numpy(),feature_names=short)
np.random.seed(17);ax=shap.plots.beeswarm(ex,max_display=10,show=False,plot_size=(11,6),s=17,alpha=.8)
ax.tick_params(axis='y',labelsize=18);ax.tick_params(axis='x',labelsize=17);ax.set_xlabel('Contribution to predicted price · $/MWh',fontsize=18)
for other in ax.figure.axes:
    if other is not ax:other.tick_params(labelsize=15);other.set_ylabel('Feature value',fontsize=16)
ax.figure.tight_layout();path=A/'mlp_shap.png';ax.figure.savefig(path,dpi=150,bbox_inches='tight');plt.close(ax.figure);image=uri(path)
add('Why the MLP changes its prediction','<div class="shap-layout"><img id="shap-image" src="'+image+'" alt="MLP grouped SHAP beeswarm"><div><h2>Reading the plot</h2>'
    +bullets(['Each dot is an hourly prediction.','Right: raises the predicted price relative to a reference; left: lowers it.','Load, wind and seasonality have the largest contributions in this sample.'])+'</div></div>',
    'SHAP explains the fitted MLP, not causality. Four illustrative 2025 days; not the 2026 evaluation.',
    'Source: reports/regional_sum/shap/physical_physical_MLP. Exact grouped interventional Shapley over ten full-day feature groups, four specified 2023 backgrounds. Derived net-load terms are recomputed for each coalition; native prediction parity checked. Colors summarize full-day profiles. Four dates are illustrative, not representative global importance.')

rt=pd.read_csv(R/'rt/metrics.csv');rt=rt.loc[rt.year.eq(2025)].set_index('model')
keys=[('Weekday/hour median','weekday_hour_median'),('OLS with transformed price','physical_ols_asinh'),('LightGBM','physical_lightgbm'),('LSTM','physical_LSTM')]
add('New extension · Forecast real-time prices',table(['No-gas model','2025 MAE · $/MWh'],[[label,f'{rt.loc[key,"mae"]:.2f}'] for label,key in keys])
    +takeaway(f'Transformed OLS reaches {rt.loc["physical_ols_asinh","mae"]:.2f}, versus {rt.loc["weekday_hour_median","mae"]:.2f} for the reference.'),
    'Target: next-day hourly average RT settlement price. 7,992 development hours; no fresh RT holdout.',
    'Source: reports/regional_sum/rt/metrics.csv. RT is the primary target. All ten configurations rerun, including MLP, ridge and separately labeled gas ablations. No recent RT quotes, SCED or same-delivery realized quantities. Annual revision certification remains incomplete.')
last['notes']='Benchmark official ERCOT wind/solar vintages at the forecast issue time. Verify desk access and publication latency before using quotes; do not assume a practical 60-quote window. Keep delayed disclosures separate.';slides.append(last)

css=(OUT/'template.css').read_text(encoding='utf-8').replace('#slide-3', '#slide-6')+'#slide-4 table{font-size:28px}#slide-4 th:first-child,#slide-4 td:first-child{width:12%}#slide-5 table{font-size:27px}#slide-5 td{padding:11px 25px 11px 0}#slide-5 th{padding-bottom:14px}#slide-5 .takeaway{margin-top:22px}'
js=(OUT/'template.js').read_text(encoding='utf-8').replace('NOTES',json.dumps([s['notes'] for s in slides]).replace('</','<\\/')).replace('DATA',json.dumps(series,separators=(',',':')))
sections=''.join(f'<section class="slide" id="slide-{i+1}" data-title="{html.escape(s["title"])}"><h1>{s["title"]}</h1>{s["body"]}<p class="foot">{s["foot"]}</p><footer><span>ERCOT power forecasting · Week 2</span><span>{i+1} / {len(slides)}</span></footer></section>' for i,s in enumerate(slides))
doc='<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Week 2 · ERCOT forecasting</title><style>'+css+'</style><div id="stage">'+sections+'</div><nav><button id="prev">←</button><button id="next">→</button><span id="count"></span><select id="jump" aria-label="Jump to slide"></select><button id="note-btn">Notes</button><button id="fs">Full screen</button><button id="print">Print</button></nav><dialog id="notes"><button>Close</button><h2>Speaker notes and sources</h2><p></p></dialog><dialog id="zoom"><button>Close</button><img src="'+image+'" alt="Enlarged MLP SHAP plot"></dialog><script>'+js+'</script></html>'
for path in [OUT/'WEEK_2_PRESENTATION.html',ROOT.parent/'week 2 pre/WEEK_2_PRESENTATION.html']:path.write_text(doc,encoding='utf-8')
(OUT/'SPEAKER_NOTES.md').write_text('\n\n'.join(f'## {i+1}. {s["title"]}\n\n{s["notes"]}' for i,s in enumerate(slides)),encoding='utf-8')
(OUT/'build_manifest.json').write_text(json.dumps({'slides':len(slides),'html_sha256':hashlib.sha256(doc.encode()).hexdigest(),'price_results':'reports/regional_sum','load_results':'reports/regional_history/load_metrics.csv'},indent=2))
(OUT/'PRESENTATION_README.md').write_text('# Week 2 presentation\n\n13 slides in the original template. Load methods and MAE: slides3–5. Price mathematical models: slide6. DA:7–11. RT:12. Slide9 switches day/week/month. Use arrow keys or the menu; Notes include sources and evaluation details. Rebuild after `python current_prices.py` using `python presentations/week2/build_week2.py`.\n',encoding='utf-8')
print('Updated',len(slides),'slides')
