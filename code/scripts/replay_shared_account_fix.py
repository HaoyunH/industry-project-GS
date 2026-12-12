"""Remove the legacy standalone stop before the one continuous shared account.

No refitting, changed features, retuned thresholds, or daily-quote alterations.
Preserves pre-fix evidence before replacing affected hourly ledgers and metrics.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import json,shutil,hashlib
import pandas as pd
from powerforecast.trading_physical_history import OUT
from powerforecast.next_day_trading import auction_replay
from powerforecast.trading_two_sided import combine_orders
from powerforecast.trading_quote_account import account_replay
from powerforecast.trading_sizing import metrics
from powerforecast.trading_jump_sizing import hit_statistics
from powerforecast.trading_performance import daily_sharpe


def task(args):
    window,group,model,key,rules=args;chunks=[]
    for year in range(2011,2027):
        p=OUT/f'models/{key}/{year}/{window}/{group}/predictions.parquet'
        z=pd.read_parquet(p,filters=[('model','==',model)])
        z=z.loc[z.split.eq('test')&z.hour_ending.between(7,22)].copy()
        rule=rules[str(year)];sides={}
        for side in ['buy','sell']:
            orders,_=auction_replay(z,rule[side]['threshold'],side=side,manage_account=False)
            if not rule[side]['enabled']:orders[['order_mw','filled_mw']]=0.
            sides[side]=orders
        chunks.append(combine_orders(sides['buy'],sides['sell']))
    o,d=account_replay(pd.concat(chunks,ignore_index=True),cost=1.)
    folder=OUT/f'ledgers/{window}/{group}/{model}'
    o.to_parquet(folder/'hourly_orders.parquet',index=False);d.to_csv(folder/'hourly_daily.csv',index=False)
    rows=[]
    for cost in [0.,1.]:
        dc=d.copy();dc.net_pnl=dc.gross_pnl-cost*dc.filled_mwh
        oc=o.copy();oc.sized_net_pnl=oc.sized_filled_mw*(oc.rt_price_usd_mwh-oc.da_actual)-cost*oc.sized_filled_mw.abs()
        for year,dy in [(0,dc),*list(dc.groupby(dc.delivery_date.dt.year))]:
            oy=oc if year==0 else oc.loc[oc.delivery_date.dt.year.eq(year)]
            rows.append(dict(window=window,group=group,model=model,style='hourly',year=int(year),cost=cost,
                **metrics(dy),**{k:v for k,v in hit_statistics(dy,oy).items() if k!='net_pnl'},
                **daily_sharpe(dy,capital=10000000.)))
    return rows


def main():
    backup=OUT/'pre_shared_account_fix_20261206';backup.mkdir(exist_ok=True)
    marker=backup/'backup_complete.json'
    if not marker.exists():
        for filename in ['strategy_metrics.csv','forecast_metrics.csv','selected_rules.json','sharpe_rankings_2013_onward.csv','verification.json']:
            source=OUT/filename
            if source.exists():shutil.copyfile(source,backup/filename)
        for p in (OUT/'ledgers').glob('*/*/*/hourly_*'):
            dest=backup/p.relative_to(OUT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
        marker.write_text(json.dumps(dict(status='Complete original hourly ledger/metric backup before correction')))
    metrics_old=pd.read_csv(backup/'strategy_metrics.csv');rules=json.loads((backup/'selected_rules.json').read_text())
    design=json.loads((OUT/'model_grid_design.json').read_text());key=design['input_version'];tasks=[]
    for window,group,model in metrics_old[['window','group','model']].drop_duplicates().itertuples(index=False,name=None):
        chosen={str(v['year']):v['rule'] for v in rules if v['window']==window and v['group']==group and v['model']==model and v['style']=='hourly'}
        assert len(chosen)==16;tasks.append((window,group,model,key,chosen))
    rows=[]
    with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as pool:
        futures={pool.submit(task,t):t for t in tasks}
        for future in as_completed(futures):
            rows.extend(future.result());print('Corrected shared account',*futures[future][:3],flush=True)
    corrected=pd.concat([metrics_old.loc[metrics_old['style'].eq('daily_average')],pd.DataFrame(rows)],ignore_index=True)
    corrected.sort_values(['window','group','model','style','cost','year']).to_csv(OUT/'strategy_metrics.csv',index=False)
    assert len(corrected)==6800
    report=dict(status='corrected',cause='Standalone auction_replay $100k 10% stop ran before continuous $10m account',
        fix='Generate unmanaged hourly auction proposals; only the continuous account applies cash, reserve and drawdown rules',
        unchanged=['All fitted models and predictions','Earlier-validation thresholds and enabled sides','Daily-average quote ledgers and results','Forecast MAEs and 15-minute valuation paths'],
        corrected_hourly_alternatives=len(tasks),backup=str(backup.relative_to(OUT)))
    (OUT/'shared_account_correction.json').write_text(json.dumps(report,indent=2)+'\n')
    design['account_replay_version']='single_shared_account_v2';(OUT/'model_grid_design.json').write_text(json.dumps(design,indent=2)+'\n')
    print('Shared-account correction complete.',flush=True)


if __name__=='__main__':main()
