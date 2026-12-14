"""Refresh public settlement labels; replay frozen price-only strategies.

Keeps physical-input strategies blocked rather than inventing missing vintages.
All source downloads and generated ledgers are separate from earlier snapshots.
"""
import argparse
import csv
import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

import torch
import joblib
import numpy as np
import pandas as pd

from .http import session, download_file
from .rt15_data import read_annual_prices, normalize
from .hourly_price_challengers import archive_series, read_dam, market_features, recent_shape
from .benchmark import features
from .prospective import interval_map
from .next_day_trading import auction_replay, audit_inputs
from .trading_sizing import size_replay, metrics, prior_risk
from .trading_jump_sizing import hit_statistics

BASE=Path(__file__).resolve().parents[2]
OUT=BASE/'output/trading_latest'
LISTING='https://www.ercot.com/misapp/servlets/IceDocListJsonWS'
DOCUMENT='https://www.ercot.com/misdownload/servlets/mirDownload'


def documents(report,raw,refresh):
    p=raw/f'listing_{report}.json'
    if refresh or not p.exists():
        r=session().get(LISTING,params={'reportTypeId':report},timeout=40);r.raise_for_status();p.write_text(r.text)
    return [r['Document'] for r in json.loads(p.read_text())['ListDocsByRptTypeRes']['DocumentList']]


def download_doc(doc,raw):
    path=raw/(str(doc['DocID'])+'.zip')
    if not path.exists():download_file(session(),DOCUMENT,path,params={'doclookupId':doc['DocID']})
    return path


def read_original_da(path,doc):
    with ZipFile(path) as z:
        name,= [n for n in z.namelist() if n.lower().endswith('.csv')]
        rows=list(csv.DictReader(StringIO(z.read(name).decode('utf-8-sig'))))
    result=[]
    for row in rows:
        if row.get('SettlementPoint',row.get('SettlementPointName'))!='HB_NORTH':continue
        day=pd.Timestamp(row['DeliveryDate']).normalize()
        he=int(str(row['HourEnding']).split(':')[0])
        flag=row['DSTFlag']
        if flag not in ['Y','N']:raise ValueError('Unknown repeated-hour flag')
        result.append(dict(delivery_start_utc=interval_map(day)[(he,flag=='Y')],price=float(row['SettlementPointPrice'])))
    if not result:raise ValueError('Missing North Hub DA rows')
    return pd.DataFrame(result)


def read_original_rt(path,doc):
    with ZipFile(path) as z:
        name,=[n for n in z.namelist() if n.lower().endswith('.csv')]
        rows=csv.DictReader(StringIO(z.read(name).decode('utf-8-sig')))
        fields=['DeliveryDate','DeliveryHour','DeliveryInterval','DSTFlag','SettlementPointPrice']
        result=normalize([tuple(row[c] for c in fields) for row in rows if row['SettlementPointName']=='HB_NORTH'])
    if len(result)!=1:raise ValueError('Expected one North Hub RT quarter per report')
    posted=pd.Timestamp(doc['PublishDate']).tz_convert('UTC')
    if posted<result.delivery_start_utc.iloc[0]+pd.Timedelta(minutes=15):raise ValueError('RT label posted before delivery ended')
    return result


def collect(end,refresh=False):
    """End is an exclusive Central delivery-day boundary, never an input cutoff."""
    OUT.mkdir(parents=True,exist_ok=True);raw=OUT/'raw';raw.mkdir(exist_ok=True)
    boundary=pd.Timestamp(end).tz_localize('America/Chicago').tz_convert('UTC')
    manifest=[];series={}
    for report,kind,name in [(13060,'da','DAMLZHBSPP_2026'),(13061,'rt','RTMLZHBSPP_2026')]:
        docs=documents(report,raw,refresh)
        doc=max([d for d in docs if d['FriendlyName']==name],key=lambda d:pd.Timestamp(d['PublishDate']))
        alternate=raw/(str(doc['DocID'])+'_'+name+'.zip')
        path=alternate if alternate.exists() else download_doc(doc,raw)
        normalized=OUT/(kind+'_annual.parquet')
        # Bind cached normalization to the exact downloaded object, not just year.
        binding=normalized.with_suffix('.sha256')
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        if normalized.exists() and binding.exists() and binding.read_text()==sha:
            d=pd.read_parquet(normalized)
        else:
            d=(read_dam(path).rename('price').reset_index() if kind=='da' else read_annual_prices(path))
            if 'delivery_start_utc' not in d:d=d.rename(columns={d.columns[0]:'delivery_start_utc'})
            d.to_parquet(normalized,index=False);binding.write_text(sha)
        d['published_at_utc']=pd.Timestamp(doc['PublishDate']).tz_convert('UTC');d['document_id']=str(doc['DocID'])
        manifest.append(dict(kind=kind,role='annual final/revised labels; not original interval availability',document=doc,sha256=sha))
        last=d.delivery_start_utc.max()
        interval_docs=documents(12331 if kind=='da' else 12301,raw,refresh)
        # DA report publication precedes its target day. Include overlap for corrections.
        lower=last-pd.Timedelta(days=2 if kind=='da' else 0)
        selected=[r for r in interval_docs if r['FriendlyName'].endswith('_csv') and
                  lower<=pd.Timestamp(r['PublishDate']).tz_convert('UTC')<boundary+pd.Timedelta(days=1)]
        def one(record):
            source=download_doc(record,raw)
            f=read_original_da(source,record) if kind=='da' else read_original_rt(source,record)
            f['published_at_utc']=pd.Timestamp(record['PublishDate']).tz_convert('UTC');f['document_id']=str(record['DocID'])
            entry=dict(kind=kind,role='original interval/daily report used as labels',document=record,
                sha256=hashlib.sha256(source.read_bytes()).hexdigest())
            return f,entry
        print('Fetching',kind,len(selected),'original reports',flush=True)
        results=[];errors=[]
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures=[pool.submit(one,r) for r in selected]
            for i,(r,future) in enumerate(zip(selected,futures)):
                try:
                    f,entry=future.result();results.append(f);manifest.append(entry)
                except Exception as e:errors.append(dict(document_id=r['DocID'],error=str(e)))
                if (i+1)%96==0:print(kind,'processed',i+1,'/',len(selected),flush=True)
        if errors:(OUT/(kind+'_capture_errors.json')).write_text(json.dumps(errors,indent=2))
        pieces=[d]+results
        joined=pd.concat(pieces,ignore_index=True).sort_values(['delivery_start_utc','published_at_utc'])
        joined=joined.loc[joined.delivery_start_utc<boundary].drop_duplicates('delivery_start_utc',keep='last')
        if not np.isfinite(joined.price).all():raise ValueError('Invalid price')
        joined.to_parquet(OUT/(kind+'_source_prices.parquet'),index=False)
        series[kind]=joined.set_index('delivery_start_utc').price.sort_index()
    (OUT/'source_manifest.json').write_text(json.dumps(dict(analysis_date='2026-12-04',exclusive_delivery_end=end,
        sources=manifest,limits='Historical prices can be revised. Original price input vintages before issue are not fully certified.'),indent=2))
    return series


def complete_hourly(quarters):
    g=quarters.resample('h').agg(['size','mean'])
    return g.loc[g['size'].eq(4),'mean']


def history_from_prices(rt,da):
    p=pd.concat([rt.rename('rt'),da.rename('da')],axis=1).dropna()
    local=p.index.tz_convert('America/Chicago');peak=(local.hour>=6)&(local.hour<22)
    p=p.loc[peak].copy();p['delivery_date']=local[peak].tz_localize(None).normalize()
    h=p.groupby('delivery_date').agg(rt_total=('rt','sum'),da_total=('da','sum'),hours=('rt','size'))
    h=h.loc[h.hours.eq(16)].reset_index();h['rt_minus_da_block']=h.rt_total-h.da_total
    h['available_at_utc']=pd.DatetimeIndex(h.delivery_date+pd.Timedelta(days=1,hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
    return h


def premium_statistics(rt,da):
    f=pd.concat([da.rename('da'),rt.rename('rt')],axis=1).dropna()
    local=f.index.tz_convert('America/Chicago');f['day']=local.tz_localize(None).normalize();f['year']=local.year;f['month']=local.month
    f['peak']=(local.hour>=6)&(local.hour<22);f['spread']=f.da-f.rt
    rows=[];months=[]
    for period,columns,output in [('year',['year'],rows),('month',['year','month'],months)]:
        for group_keys,g in f.groupby(columns):
            keys=group_keys if isinstance(group_keys,tuple) else (group_keys,)
            for name,z in [('all_hours',g),('peak_HE07_22',g.loc[g.peak])]:
                daily=z.groupby('day').spread.mean()
                output.append(dict(zip(columns,keys),scope=name,hours=len(z),days=len(daily),first_delivery=str(z.index.min()),
                    last_delivery=str(z.index.max()),mean_da=float(z.da.mean()),mean_rt=float(z.rt.mean()),
                    mean_da_minus_rt=float(z.spread.mean()),median_da_minus_rt=float(z.spread.median()),
                    fraction_hours_da_higher=float(z.spread.gt(0).mean()),fraction_days_average_da_higher=float(daily.gt(0).mean())))
    return pd.DataFrame(rows),pd.DataFrame(months)


def analyze():
    old_rt,old_da=archive_series(BASE/'output/rt15')
    source_rt=pd.read_parquet(OUT/'rt_source_prices.parquet').set_index('delivery_start_utc').price
    source_da=pd.read_parquet(OUT/'da_source_prices.parquet').set_index('delivery_start_utc').price
    # Keep 2021–2025 frozen sources; refresh only the 2026 portion.
    rt=pd.concat([old_rt.loc[old_rt.index.tz_convert('America/Chicago').year<2026],complete_hourly(source_rt)]).sort_index()
    da=pd.concat([old_da.loc[old_da.index.tz_convert('America/Chicago').year<2026],source_da]).sort_index()
    if not rt.index.is_unique or not da.index.is_unique:raise ValueError('Duplicate price hour')
    annual,monthly=premium_statistics(rt,da);annual.to_csv(OUT/'annual_da_rt_premium.csv',index=False);monthly.to_csv(OUT/'monthly_da_rt_premium.csv',index=False)
    panel=pd.concat([rt.rename('rt_price_usd_mwh'),da.rename('da_actual')],axis=1)
    local=panel.index.tz_convert('America/Chicago');panel['delivery_start_utc']=panel.index
    panel['delivery_date']=local.tz_localize(None).normalize();panel['hour_ending']=local.hour+1
    panel['issue_at_utc']=pd.DatetimeIndex(panel.delivery_date-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
    panel=panel.loc[(panel.delivery_date.dt.year>=2024)&panel.hour_ending.between(7,22)].reset_index(drop=True)
    missing=panel.loc[panel[['rt_price_usd_mwh','da_actual']].isna().any(axis=1)].copy();missing.to_csv(OUT/'excluded_price_hours.csv',index=False)
    panel=panel.dropna(subset=['rt_price_usd_mwh','da_actual'])
    count=panel.groupby('delivery_date').size();panel=panel.loc[panel.delivery_date.isin(count[count.eq(16)].index)].reset_index(drop=True)
    audit_inputs(panel)
    calendar=pd.DataFrame(features(panel,'fourier'),columns=[f'calendar_{i}' for i in range(20)])
    x=pd.concat([calendar,market_features(panel,rt,da),recent_shape(panel,rt,da)],axis=1)
    forecasts={'recent':dict(rt=x.market_rt_hour_27d_median,spread=x.market_rt_hour_27d_median-x.market_da_hour_27d_median)}
    hashes={}
    for family in ['lightgbm_calendar_price']:
        pair={}
        for target in ['rt','spread']:
            path=BASE/f'output/trading_model_expansion/{family}_{target}.joblib';bundle=joblib.load(path)
            if not set(bundle['features']).issubset(x.columns):raise ValueError('Non-price feature in restricted replay')
            pair[target]=bundle['model'].predict(x[bundle['features']]);hashes[family+'_'+target]=hashlib.sha256(path.read_bytes()).hexdigest()
        forecasts[family]=pair
    thresholds={r['model']:r['threshold'] for folder in ['next_day_trading','trading_model_expansion']
                for r in json.loads((BASE/f'output/{folder}/run.json').read_text())['thresholds']}
    h=history_from_prices(rt,da);h.to_csv(OUT/'market_risk_history.csv',index=False)
    rules=json.loads((BASE/'output/trading_position_sizing/sizing_rules.json').read_text());ref=rules['reference_vol_2024_median']
    original=pd.read_csv(BASE/'code/reports/model_orchestrations/trading_strategies/evidence/sell_recent_constant_1mw_daily.csv')
    old_days=pd.to_datetime(original.delivery_date)
    rows=[]
    for name,pair in forecasts.items():
        for side in ['sell','buy']:
            label=('sell_' if side=='sell' else '')+('recent_spread' if name=='recent' and side=='buy' else name)
            f=panel.copy();f['predicted_rt']=pair['rt'];f['predicted_spread']=pair['spread']
            # Same 333 earlier comparison days; all complete eligible 2026 days.
            f=f.loc[f.delivery_date.isin(old_days)|f.delivery_date.dt.year.eq(2026)].copy()
            orders,_=auction_replay(f,thresholds[label],side=side)
            for policy in ['constant_1mw','inverse_volatility']:
                for cost in [1.,5.]:
                    ledger,daily=size_replay(orders,h,policy,side,thresholds[label],ref,cost=cost)
                    if cost==1:
                        ledger.to_csv(OUT/f'{label}_{policy}_orders.csv',index=False);daily.to_csv(OUT/f'{label}_{policy}_daily.csv',index=False)
                    for year,g in daily.groupby(daily.delivery_date.dt.year):
                        o=ledger.loc[pd.to_datetime(ledger.delivery_date).dt.year.eq(year)]
                        rows.append(dict(model=label,policy=policy,cost=cost,year=int(year),threshold=thresholds[label],
                            start=str(g.delivery_date.min().date()),end=str(g.delivery_date.max().date()),
                            **metrics(g),**{k:v for k,v in hit_statistics(g,o).items() if k not in ['net_pnl']}))
    result=pd.DataFrame(rows);result.to_csv(OUT/'latest_strategy_metrics.csv',index=False)
    physical=pd.read_parquet(BASE/'code/reports/market_regimes_extended/model_inputs.parquet')
    gap=physical.loc[physical.delivery_date.dt.year.eq(2026),['delivery_date','delivery_start_utc','issue_at_utc','component_labels_available_at_utc']]
    gap.to_csv(OUT/'physical_strategy_blocked_rows.csv',index=False)
    info=dict(analysis_date='2026-12-04',latest_complete_2026_day=str(result.loc[result.year.eq(2026),'end'].max()),
        rt_2026_quarters=len(source_rt),da_2026_hours=len(source_da),retrained=False,thresholds_reselected=False,
        model_sha256=hashes,carried_account='Run continuously across retained 2025 and 2026 dates; do not reset cash/reserves at year boundary.',
        evaluated='Existing frozen price-only LightGBM and recent same-hour median; buy and sell controls; no new winner selection.',
        blocked='Full-feature RF/XGB/LSTM cannot be extended faithfully: 2026 physical inputs stop October20 with missing component-source clocks. No substitution with future actuals or fabricated timestamps.',
        limits=['2026 has previously been inspected for forecasting; this is a new strategy replay, not a pristine untouched test.',
                'Final/revised archive prices proxy historical as-published price inputs; original vintages not fully certified.',
                'Recent original reports may still be corrected. Capture gaps are excluded, never forward-filled.',
                'All fills/costs/cash rules remain historical auction assumptions, not actual executions.'])
    (OUT/'latest_run.json').write_text(json.dumps(info,indent=2));print(result.loc[(result.year==2026)&(result.policy=='constant_1mw')].to_string(index=False),flush=True)
    write_report_update(annual,result,info)


def write_report_update(annual,result,info):
    """Persist an explicit new cohort rather than replacing the 2025 findings."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    destination=BASE/'code/reports/final_project/latest_data'
    destination.mkdir(parents=True,exist_ok=True)
    concentration=[];rng=np.random.default_rng(171204)
    for model in ['sell_recent','sell_lightgbm_calendar_price']:
        for policy in ['constant_1mw','inverse_volatility']:
            d=pd.read_csv(OUT/f'{model}_{policy}_daily.csv')
            d=d.loc[pd.to_datetime(d.delivery_date).dt.year.eq(2026)]
            values=d.net_pnl.to_numpy();n=len(values)
            starts=rng.integers(n,size=(4000,(n+6)//7))
            ix=((starts[:,:,None]+np.arange(7))%n).reshape(4000,-1)[:,:n]
            uncertainty=values[ix].sum(axis=1)
            best=d.nlargest(2,'net_pnl')
            concentration.append(dict(model=model,policy=policy,cost=1.,days=n,
                net_pnl=float(values.sum()),best_two_days='; '.join(best.delivery_date),best_two_total=float(best.net_pnl.sum()),
                net_excluding_best_two=float(values.sum()-best.net_pnl.sum()),
                exploratory_bootstrap_7day_low=float(np.quantile(uncertainty,.025)),
                exploratory_bootstrap_7day_high=float(np.quantile(uncertainty,.975))))
    pd.DataFrame(concentration).to_csv(OUT/'latest_concentration_metrics.csv',index=False)
    for name in ['annual_da_rt_premium.csv','monthly_da_rt_premium.csv','latest_strategy_metrics.csv','latest_concentration_metrics.csv',
                 'source_manifest.json','latest_run.json','excluded_price_hours.csv','physical_strategy_blocked_rows.csv']:
        shutil.copyfile(OUT/name,destination/name)
    for model in ['sell_recent','sell_lightgbm_calendar_price','recent_spread','lightgbm_calendar_price']:
        for policy in ['constant_1mw','inverse_volatility']:
            for suffix in ['daily','orders']:
                name=f'{model}_{policy}_{suffix}.csv';shutil.copyfile(OUT/name,destination/name)
    # Retain original frozen model files, exact feature order and hashes for this replay.
    for target in ['rt','spread']:
        source=BASE/f'output/trading_model_expansion/lightgbm_calendar_price_{target}.joblib'
        shutil.copyfile(source,destination/source.name)
    fig,axes=plt.subplots(1,2,figsize=(12,4.7))
    year=annual.pivot(index='year',columns='scope',values='mean_da_minus_rt')
    x=np.arange(len(year));axes[0].bar(x-.18,year.all_hours,.35,label='All hours')
    axes[0].bar(x+.18,year.peak_HE07_22,.35,label='Peak HE07–22')
    axes[0].set_xticks(x,[str(i)+(' YTD' if i==2026 else '') for i in year.index],rotation=25)
    axes[0].set(title='North Hub DA minus RT: unconditional averages',xlabel='Delivery year',ylabel='Average DA−RT (USD/MWh)');axes[0].legend(fontsize=8)
    for model,label in [('sell_recent','Recent median sell'),('sell_lightgbm_calendar_price','Frozen price-only LightGBM sell')]:
        d=pd.read_csv(OUT/f'{model}_constant_1mw_daily.csv');d=d.loc[pd.to_datetime(d.delivery_date).dt.year.eq(2026)]
        axes[1].plot(pd.to_datetime(d.delivery_date),d.net_pnl.cumsum(),label=label)
    axes[1].set(title='2026 replay through December 3; $1/MWh cost',xlabel='Delivery date',ylabel='Cumulative net P&L (USD)');axes[1].legend(fontsize=8);axes[1].tick_params(axis='x',rotation=25)
    for ax in axes:ax.axhline(0,color='black',lw=.6);ax.grid(alpha=.15)
    fig.tight_layout();fig.savefig(destination/'latest_results.png',dpi=160);plt.close(fig)
    def table(headers,rows):
        return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+''.join('| '+' | '.join(map(str,row))+' |\n' for row in rows)
    text='''## 15. December 4 update: historical premiums and an extended frozen-strategy replay

This extension uses refreshed public 2026 DA and RT annual archives posted November 29, plus retained original daily DA and quarter-hour RT reports, to cover **January 1–December 3, 2026: 337 complete peak days, 5,392 peak hours**. December 4 is excluded as an unfinished delivery day. No source gap is forward-filled. The annual source snapshots and original report identifiers/checksums are in `latest_data/source_manifest.json`. These recent settlement reports may still be corrected.

### 15.1 Has day-ahead always traded at a premium?

No. The average depends on year and hour block, and a positive annual average does not mean every month, day or hour has a premium. Across our complete 2021–2025 history, all-hours DA averaged **$2.94/MWh below RT in 2021**, despite DA exceeding RT in a majority of individual hours. Rare expensive RT intervals can reverse the annual average. Peak annual averages were positive in every complete year we examined, but this does not establish a universal or permanent peak premium.

'''
    pairs=annual.pivot(index='year',columns='scope',values='mean_da_minus_rt')
    text+=table(['Year','All-hour mean DA−RT, $/MWh','Peak mean DA−RT, $/MWh'],
        [(str(y)+(' through Dec 3' if y==2026 else ''),f'{r.all_hours:.2f}',f'{r.peak_HE07_22:.2f}') for y,r in pairs.iterrows()])
    text+='''
The unconditional 2026 peak average remains positive (about $1.37/MWh), yet the median's selected filled trades lose money. The market-wide average spread is not the strategy's conditional payoff. The correct benchmark is an actual submitted-order rule on the same dates, not an assumption that all hours clear at favorable prices. This study tests North Hub, not every ERCOT location or all history before 2021.

### 15.2 The trade threshold is on a prediction, not a guaranteed realized spread

The frozen sell triggers require predicted mean peak DA−RT > buffer + $1/MWh: Random Forest >$6, XGBoost >$3, recent median >$1, and price-only LightGBM >$3. Buffers were selected on 2024 and are unchanged. Each hourly offer also has its own limit. A realized RT spike after clearing can still cause a loss even when the predicted premium exceeded the threshold. Fee sensitivity changes costs without reselecting the trigger.

### 15.3 What could be extended faithfully

We replayed the **already fitted price-only LightGBM** and recent same-hour median, with their buy/sell controls. Calendar and past-price features are reconstructed using the original cutoff guards. Historical annual prices are final/revised proxies, not a fully recovered set of original price vintages. Models, feature definitions and thresholds are unchanged; no 2026 outcome is used for retraining or buffer selection. The full-feature RF/XGB/LSTM strategies remain **not evaluated on this extension**: the physical-feature panel stops October 20 and its 720 2026 rows lack component training-source availability timestamps. None were fabricated, imputed as known, or replaced with realized weather/generation. Price-only LightGBM is a separate ablation, not the full physical LightGBM or the 15-minute two-part model.

The account runs continuously across the retained 333 comparison days in 2025 and all complete 2026 days; pending reserves/cash are not reset at January 1. Within-2026 metrics use the 337 days. The earlier 2025 median replay was reproduced to floating-point precision. The common $5m assumed account, stress budgets, cash lock, 0.01MW research granularity, partial hourly fills and cost assumptions remain unchanged. These dates have already supported forecasting research, so the extension is a chronological strategy test, not a wholly untouched research holdout or proof of executed profitability.

'''
    selected=result.loc[result.year.eq(2026)&result.policy.eq('constant_1mw')]
    labels={'sell_recent':'Recent median sell','sell_lightgbm_calendar_price':'Price-only LightGBM sell',
            'recent_spread':'Recent median buy','lightgbm_calendar_price':'Price-only LightGBM buy'}
    rows=[]
    for r in selected.itertuples():
        hit='Undefined: no fills' if r.traded_days==0 else f'{100*r.daily_hit_ratio:.1f}% ({r.winning_days}/{r.traded_days})'
        rows.append((labels[r.model],f'${r.cost:.0f}',f'${r.net_pnl:,.2f}',hit,f'${r.max_drawdown:,.2f}',f'{r.filled_mwh:,.2f}'))
    text+=table(['Frozen strategy','Cost/MWh','2026 net P&L','Profitable traded days','2026 max drawdown','Filled MWh'],rows)
    text+='''
![Figure 4. Refreshed North Hub annual mean spreads, 2021–2026 YTD, and frozen strategy cumulative 2026 net P&L through December 3. The plotted account requests 1MW before common caps; costs are $1/MWh.](latest_data/latest_results.png)

### 15.4 Profit concentration and sizing caution

The price-only LightGBM sell earns $7,811.53 at $1/MWh cost, versus the median's −$6,438.17. But January 25 and 26 contribute **$9,468.63**, exceeding the year's entire profit. Removing those two winning days gives **−$1,657.10**. Even at $5/MWh cost, the positive headline is concentrated in these events. The replay therefore does not establish stable year-round superiority or a deployable strategy. Original entry/settlement rows are in `latest_data/`.

Inverse-volatility sizing changes LightGBM profit to $10,046.56 and drawdown to $3,866.85, compared with $7,811.53 and $2,957.94 for constant requested quantity. It increases profit and dollar risk, with different exposure; it does not unambiguously improve the strategy. The median remains loss-making under inverse-volatility sizing (−$4,637.93). Seven-operating-day exploratory bootstrap and remove-best-two diagnostics are saved in `latest_concentration_metrics.csv`; neither corrects for research selection. Nominal returns on the illustrative $5m account remain small and omit unverified fixed/funding costs.

The conclusion is narrower than “sell DA because it usually has a premium”: a rule needs to identify the right dates and hours, survive rare RT shocks, and remain attractive after actual access, collateral and execution costs. A new independent period and authentic physical-feature vintages are still needed before the previously preferred full Random Forest strategy can be compared on this extension.
'''
    # Update recorded numeric examples if an official correction changes this
    # dated snapshot; never let a regenerated plot disagree with hardcoded prose.
    key=result.loc[result.year.eq(2026)&result.cost.eq(1)].set_index(['model','policy'])
    light=key.loc[('sell_lightgbm_calendar_price','constant_1mw')]
    median=key.loc[('sell_recent','constant_1mw')]
    light_vol=key.loc[('sell_lightgbm_calendar_price','inverse_volatility')]
    median_vol=key.loc[('sell_recent','inverse_volatility')]
    c=next(r for r in concentration if r['model']=='sell_lightgbm_calendar_price' and r['policy']=='constant_1mw')
    def signed_money(value):return ('−$' if value<0 else '$')+f'{abs(value):,.2f}'
    substitutions={
        '$7,811.53':signed_money(light.net_pnl),'−$6,438.17':signed_money(median.net_pnl),
        '$9,468.63':signed_money(c['best_two_total']),'−$1,657.10':signed_money(c['net_excluding_best_two']),
        '$10,046.56':signed_money(light_vol.net_pnl),'$3,866.85':signed_money(light_vol.max_drawdown),
        '$2,957.94':signed_money(light.max_drawdown),'−$4,637.93':signed_money(median_vol.net_pnl)}
    text=replacements(text,substitutions)
    (BASE/'code/reports/final_project/LATEST_DATA_UPDATE.md').write_text(text)
    paper=BASE/'code/reports/final_project/FINAL_PROJECT_REPORT.md';content=paper.read_text()
    if '## 15. December 4 update:' in content:
        before,tail=content.split('## 15. December 4 update:',1);_,after=tail.split('## Appendix A.',1)
        later=''
        if '## 16. Recovered physical inputs,' in tail:
            later='## 16. Recovered physical inputs,'+tail.split('## 16. Recovered physical inputs,',1)[1].split('## Appendix A.',1)[0]
        content=before+text+'\n\n'+later+'\n\n## Appendix A.'+after
    else:content=content.replace('## Appendix A.',text+'\n\n## Appendix A.',1)
    paper.write_text(content)


def replacements(text,values):
    # One pass prevents a newly substituted value matching another old value.
    import re
    return re.sub('|'.join(re.escape(k) for k in values),lambda m:values[m.group()],text)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--end',default='2026-12-04');p.add_argument('--download',action='store_true');p.add_argument('--refresh',action='store_true');a=p.parse_args()
    if a.download:collect(a.end,a.refresh)
    analyze()
