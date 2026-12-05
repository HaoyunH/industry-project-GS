"""Package saved research evidence and render the project paper offline.

Never downloads data or refits estimators. Source metrics retain their original
scope and denominators; the evidence catalogue is not a pooled leaderboard.
Run from any working directory with the project environment.
"""
from pathlib import Path
import base64
import csv
import hashlib
import html
import importlib.metadata
import json
import re
import shutil

import torch
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[2]
OUT = BASE / 'code/reports/final_project'
STRATEGIES = BASE / 'code/reports/model_orchestrations/trading_strategies'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inline(text):
    text = html.escape(text)
    text = re.sub(r'`([^`]+)`', r'<code>\1</code>', text)
    text = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', text)
    text = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'<a href="\2">\1</a>', text)
    return text


def render_markdown(text):
    """Small renderer for this paper's headings, paragraphs, tables and fences."""
    out, paragraph, code, table = [], [], None, []
    def flush():
        if paragraph:
            out.append('<p>' + inline(' '.join(paragraph)) + '</p>'); paragraph.clear()
        if table:
            header, *rows = table
            body = '<thead><tr>' + ''.join('<th>'+inline(x)+'</th>' for x in header) + '</tr></thead><tbody>'
            body += ''.join('<tr>' + ''.join('<td>'+inline(x)+'</td>' for x in row) + '</tr>' for row in rows)
            out.append('<div class="table-wrap"><table>'+body+'</tbody></table></div>');table.clear()
    for line in text.splitlines():
        if line.startswith('```'):
            if code is None: flush();code=[]
            else: out.append('<pre>'+html.escape('\n'.join(code))+'</pre>');code=None
            continue
        if code is not None: code.append(line);continue
        if line.startswith('|'):
            if paragraph: flush()
            values=[x.strip() for x in line.strip().strip('|').split('|')]
            if not all(re.fullmatch(r':?-+:?', x) for x in values): table.append(values)
            continue
        if table: flush()
        image=re.fullmatch(r'!\[([^\]]*)\]\(([^)]+)\)',line)
        if image:
            flush();p=OUT/image[2]
            out.append('<figure><img alt="'+html.escape(image[1])+'" src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'"><figcaption>'+inline(image[1])+'</figcaption></figure>');continue
        heading=re.match(r'^(#{1,4}) (.+)',line)
        if heading:
            flush();level=len(heading[1]);out.append(f'<h{level}>'+inline(heading[2])+f'</h{level}>');continue
        if not line.strip(): flush();continue
        if line.startswith('- '): flush();out.append('<p class="bullet">• '+inline(line[2:])+'</p>');continue
        paragraph.append(line)
    flush()
    return '\n'.join(out)


def capture_metrics():
    evidence=OUT/'evidence';evidence.mkdir(parents=True,exist_ok=True)
    sources=[]; models=[];seen={}
    for root in (BASE/'code/reports', BASE/'output'):
        for p in sorted(root.rglob('*.csv')):
            if OUT in p.parents or STRATEGIES in p.parents:continue
            if not any(k in p.name.lower() for k in ('metric','score','comparison','calibration','hit_ratio')):continue
            try:
                with p.open(newline='') as file:
                    reader=csv.DictReader(file);rows=list(reader);columns=reader.fieldnames or []
            except (UnicodeError,csv.Error):continue
            if not rows or len(rows)>20000:continue
            if not any(c in columns for c in ('mae','net_pnl','mae_before','mae_after','mean_brier','daily_hit_ratio','rmse')):continue
            checksum=digest(p);source=str(p.relative_to(BASE))
            if checksum not in seen:
                filename=f'{len(seen):03d}_{p.name}'
                shutil.copyfile(p,evidence/filename);seen[checksum]=filename
            copy=seen[checksum]
            sources.append(dict(source=source,evidence='evidence/'+copy,rows=len(rows),sha256=checksum,
                scope='Native source scope; do not pool model rows across horizons, years, cohorts or timing assumptions.',columns='; '.join(columns)))
            for row in rows:
                model=next((row[c] for c in ('model','model_id','estimator','strategy','name') if row.get(c)),None)
                if model:
                    models.append(dict(source=source,evidence='evidence/'+copy,model=model,
                        year=row.get('year',''),split=row.get('split',''),target=row.get('target_name',row.get('target','')),
                        phase=row.get('phase',''),policy=row.get('policy',''),n=row.get('n',row.get('days','')),
                        mae=row.get('mae',''),net_pnl=row.get('net_pnl','')))
    pd.DataFrame(sources).to_csv(OUT/'evidence_index.csv',index=False)
    pd.DataFrame(models).drop_duplicates().to_csv(OUT/'model_results_index.csv',index=False)
    return sources,models


def package_strategies():
    STRATEGIES.mkdir(parents=True,exist_ok=True)
    run=json.loads((BASE/'output/trading_model_expansion/run.json').read_text())
    old=json.loads((BASE/'output/next_day_trading/run.json').read_text())
    thresholds={r['model']:r['threshold'] for r in old['thresholds']+run['thresholds']}
    contract=dict(status='Historical research; no live execution',train='2023',selection='2024',evaluation='2025, previously researched',
        training_labels_available_by_utc='2024-01-01T15:00:00Z',frozen_rule_available_by_utc='2025-01-01T15:00:00Z',
        issue='09:00 America/Chicago previous day',
        target='Hourly North Hub RT and RT-minus-DA, USD/MWh',delivery='HE07–22, 16 independently clearing hourly orders',
        input_clock='latest_input_available_at_utc <= issue_at_utc; authentic original vintages remain caller responsibility',
        cost_used_for_signals_usd_mwh=1.,strategies={})
    for name in ('random_forest','xgboost'):
        row=dict(threshold_usd_mwh=thresholds['sell_'+name],artifacts={},sha256={},features={})
        for target in ('rt','spread'):
            source=BASE/f'output/trading_model_expansion/{name}_{target}.joblib'
            dest=STRATEGIES/source.name;shutil.copyfile(source,dest)
            bundle=joblib.load(source)
            row['artifacts'][target]=dest.name;row['sha256'][target]=digest(dest)
            row['features'][target]=bundle['features']
        contract['strategies'][name]=row
    contract['strategies']['recent_median']=dict(threshold_usd_mwh=thresholds['sell_recent'],
        features=['market_rt_hour_27d_median','market_da_hour_27d_median'],
        rule='Median same-delivery-hour observations shifted 2 through 28 exact UTC days; not the full-history weekday/hour median.')
    (STRATEGIES/'contract.json').write_text(json.dumps(contract,indent=2)+'\n')
    artifacts=STRATEGIES/'evidence';artifacts.mkdir(exist_ok=True)
    for name in ('run.json','feature_audit.json'):
        shutil.copyfile(BASE/'output/trading_model_expansion'/name,artifacts/name)
    for name in ('fitted_parameters.json','residual_parameters.json','residual_distribution_calibration.csv','forecast_error_sizing_comparison.csv',
                 'forecast_error_jump_parameters.csv','existing_strategy_hit_ratios.csv'):
        shutil.copyfile(BASE/'output/trading_jump_sizing'/name,artifacts/name)
    for model in ('sell_random_forest','sell_xgboost','sell_recent','sell_lightgbm','sell_lstm'):
        for suffix in ('daily','orders'):
            source=BASE/f'output/trading_position_sizing/{model}_constant_1mw_{suffix}.csv'
            shutil.copyfile(source,artifacts/source.name)
            source=BASE/f'output/trading_jump_sizing/{model}_residual_jump_tail_{suffix}.csv'
            shutil.copyfile(source,artifacts/source.name)
    # Historical feature example, not synthetic or a live recommendation. No target labels.
    features=pd.read_parquet(BASE/'output/trading_model_expansion/features.parquet')
    orders=pd.read_csv(artifacts/'sell_random_forest_constant_1mw_orders.csv')
    day=orders.loc[orders.delivery_date.eq('2025-08-12')].copy()
    example=features.merge(day[['delivery_start_utc','hour_ending']].assign(
        delivery_start_utc=lambda x:pd.to_datetime(x.delivery_start_utc,utc=True)),on='delivery_start_utc',validate='one_to_one')
    original=pd.read_parquet(BASE/'code/reports/market_regimes_extended/model_inputs.parquet')
    clocks=['component_labels_available_at_utc','region_available_at_utc','load_labels_available_at_utc','capacity_available_at_utc']
    stamps=original.set_index('delivery_start_utc')[clocks].apply(lambda c:pd.to_datetime(c,utc=True))
    # Price-history availability is a declared replay assumption bounded by issue.
    example['latest_input_available_at_utc']=example.issue_at_utc
    for col in clocks:
        if not (pd.to_datetime(stamps[col].reindex(example.delivery_start_utc).to_numpy(),utc=True)<=pd.DatetimeIndex(example.issue_at_utc)).all():
            raise ValueError('Example contains late source clock')
    example.to_csv(STRATEGIES/'example_as_of_features.csv',index=False)
    day[['delivery_start_utc','predicted_rt','predicted_spread','order_mw','limit_usd_mwh']].to_csv(STRATEGIES/'example_expected_orders.csv',index=False)
    versions={name:importlib.metadata.version(name) for name in ('numpy','pandas','scipy','scikit-learn','lightgbm','xgboost','torch','joblib')}
    (STRATEGIES/'runtime_versions.json').write_text(json.dumps(versions,indent=2)+'\n')


def summarize():
    sizing=pd.read_csv(BASE/'output/trading_position_sizing/sizing_metrics.csv')
    hits=pd.read_csv(BASE/'output/trading_jump_sizing/existing_strategy_hit_ratios.csv')
    baseline=sizing.loc[sizing.policy.eq('constant_1mw')&sizing.capital.eq(5000000)&sizing.granularity_mw.eq(.01)&sizing.cost.eq(1)]
    headline=baseline.merge(hits.loc[hits.policy.eq('constant_1mw'),['model','winning_days','traded_days','daily_hit_ratio','filled_hour_hit_ratio']],on='model',validate='one_to_one')
    headline.to_csv(OUT/'strategy_comparison.csv',index=False)
    pair=[]
    median=pd.read_csv(BASE/'output/trading_position_sizing/sell_recent_constant_1mw_daily.csv').set_index('delivery_date')
    rng=np.random.default_rng(1704)
    for model in ('sell_random_forest','sell_xgboost','sell_lightgbm','sell_lstm'):
        d=pd.read_csv(BASE/f'output/trading_position_sizing/{model}_constant_1mw_daily.csv').set_index('delivery_date')
        if not d.index.equals(median.index):raise ValueError('Mismatched strategy dates')
        delta=(d.net_pnl-median.net_pnl).to_numpy();n=len(delta)
        ix=(rng.integers(n,size=(4000,(n+6)//7))[:,:,None]+np.arange(7))%n
        samples=delta[ix.reshape(4000,-1)[:,:n]].sum(axis=1)
        same=d.filled_mwh.gt(0)
        pair.append(dict(model=model,common_days=n,dollar_pnl_minus_median=float(delta.sum()),
            bootstrap7day_low=float(np.quantile(samples,.025)),bootstrap7day_high=float(np.quantile(samples,.975)),
            own_active_days=int(same.sum()),model_pnl_on_own_active_days=float(d.loc[same,'net_pnl'].sum()),
            median_pnl_on_model_active_days=float(median.loc[same,'net_pnl'].sum()),
            note='Equal requested baseline and account constraints; different fills and exposure. Bootstrap exploratory, no selection correction.'))
    pd.DataFrame(pair).to_csv(OUT/'median_paired_comparison.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,4.7))
    for model,label in [('sell_random_forest','Random Forest'),('sell_xgboost','XGBoost'),('sell_recent','Recent same-hour median')]:
        d=pd.read_csv(BASE/f'output/trading_position_sizing/{model}_constant_1mw_daily.csv')
        axes[0].plot(pd.to_datetime(d.delivery_date),d.net_pnl.cumsum(),label=label)
    axes[0].set(title='Next-day auction strategies: 2025 historical replay',xlabel='Delivery date',ylabel='Cumulative net P&L (USD)')
    axes[0].legend(fontsize=8);axes[0].tick_params(axis='x',rotation=25)
    for policy,label in [('constant_1mw','1 MW requested'),('residual_jump_tail','Forecast-error jump-tail sizing')]:
        directory='trading_position_sizing' if policy=='constant_1mw' else 'trading_jump_sizing'
        d=pd.read_csv(BASE/f'output/{directory}/sell_random_forest_{policy}_daily.csv')
        axes[1].plot(pd.to_datetime(d.delivery_date),d.net_pnl.cumsum(),label=label)
    axes[1].set(title='Random Forest: changing position size',xlabel='Delivery date',ylabel='Cumulative net P&L (USD)')
    axes[1].legend(fontsize=8);axes[1].tick_params(axis='x',rotation=25)
    for ax in axes: ax.axhline(0,color='black',lw=.6);ax.grid(alpha=.15)
    fig.tight_layout();fig.savefig(OUT/'strategy_results.png',dpi=160);plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    sources,models=capture_metrics()
    package_strategies();summarize()
    shutil.copyfile(BASE/'output/trading_jump_sizing/MATHEMATICAL_SIZING_REPORT.html',OUT/'MATHEMATICAL_SIZING_REPORT.html')
    for source,name in [(BASE/'code/reports/regional_sum/rt/shap/physical_lightgbm/beeswarm.png','shap_tree.png'),
                        (BASE/'code/reports/regional_sum/rt/shap/physical_LSTM/beeswarm.png','shap_lstm.png')]:
        shutil.copyfile(source,OUT/name)
    methods=[]
    for p in sorted((BASE/'code/reports').rglob('method.json')):
        methods.append(dict(source=str(p.relative_to(BASE)),method=json.loads(p.read_text())))
    (OUT/'shap_methods.json').write_text(json.dumps(methods,indent=2)+'\n')
    inventory=[]
    for p in sorted((BASE/'code/powerforecast').glob('*.py')):
        text=p.read_text()
        if not any(word in text.lower() for word in ('regress','forecast','model','shap','trading')):continue
        inventory.append(dict(source=str(p.relative_to(BASE)),sha256=digest(p),
            tests=str((BASE/'code/tests'/('test_'+p.name)).relative_to(BASE)) if (BASE/'code/tests'/('test_'+p.name)).exists() else '',
            status='Source present; successful evaluated runs require a matching evidence entry. Source presence is not a performance claim.'))
    pd.DataFrame(inventory).to_csv(OUT/'source_inventory.csv',index=False)
    text=(OUT/'FINAL_PROJECT_REPORT.md').read_text()
    appendix='\n\n## Appendix E. Complete metric-source register\n\nThe following '+str(len(sources))+' native metric sources are included. Original scopes and denominators are retained; duplicate content shares one snapshot. The model-results index is a lookup, not a cross-horizon leaderboard.\n\n'
    appendix+='| Original repository source | Rows | Saved evidence |\n|---|---:|---|\n'
    for row in sources:appendix+='| `'+row['source']+'` | '+str(row['rows'])+' | ['+Path(row['evidence']).name+']('+row['evidence']+') |\n'
    (OUT/'EVIDENCE_REGISTER.md').write_text(appendix)
    style='''body{margin:0;background:#f4f3ef;color:#1d2c38;font:17px/1.7 Georgia,serif}main{max-width:1050px;margin:40px auto;padding:50px 65px;background:white}h1,h2,h3,h4{font-family:Arial,sans-serif;line-height:1.25;color:#173f4a}h1{font-size:34px}h2{margin-top:48px;border-top:1px solid #d8dddd;padding-top:24px;font-size:25px}h3{font-size:20px;margin-top:30px}a{color:#126c79}p{margin:14px 0}table{border-collapse:collapse;width:100%;font:13px/1.5 Arial,sans-serif}td,th{padding:9px;border-bottom:1px solid #ccd4d4;text-align:left;vertical-align:top}th{background:#eaf0ef}.table-wrap{overflow:auto;margin:22px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f4f3;padding:18px;font:14px/1.6 monospace}code{font:13px monospace}img{width:100%;height:auto}figure{margin:25px 0}figcaption{font:13px/1.5 Arial,sans-serif;color:#485860}.bullet{padding-left:12px}nav{font:14px Arial,sans-serif;padding:15px;background:#eaf0ef}details{margin-top:35px}summary{cursor:pointer;font-family:Arial,sans-serif}@media(max-width:700px){main{padding:24px 18px;margin:0}h1{font-size:27px}}@media print{body,main{background:white;margin:0;padding:0}h2{break-after:avoid}figure,table{break-inside:avoid}nav{display:none}}'''
    body=render_markdown(text)+'<details><summary>Complete metric-source register</summary>'+render_markdown(appendix)+'</details>'
    document='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ERCOT Forecasting and Trading — Final Research Report</title><style>'+style+'</style></head><body><main><nav>Research synthesis · 4 December 2026 · Offline report · <a href="FINAL_PROJECT_REPORT.md">Markdown source</a> · <a href="strategy_comparison.csv">Strategy results</a> · <a href="model_results_index.csv">All saved model results</a></nav>'+body+'</main></body></html>'
    from powerforecast.trading_consensus import insert_report_section
    document = insert_report_section(document)
    (OUT/'FINAL_PROJECT_REPORT.html').write_text(document)
    manifests=[]
    for root in (OUT,STRATEGIES):
        for p in sorted(root.rglob('*')):
            if p.is_file() and p.name!='artifact_manifest.json':manifests.append(dict(path=str(p.relative_to(BASE)),bytes=p.stat().st_size,sha256=digest(p)))
    (OUT/'artifact_manifest.json').write_text(json.dumps(manifests,indent=2)+'\n')
    print(json.dumps(dict(metric_sources=len(sources),model_result_rows=len(models),artifacts=len(manifests),report=str((OUT/'FINAL_PROJECT_REPORT.html').relative_to(BASE)))))


if __name__=='__main__':main()
