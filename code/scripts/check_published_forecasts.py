"""Recreate the current ERCOT sample ledger and as-of residual-load proxy."""
from pathlib import Path
import sys,json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from powerforecast.ercot_published_forecasts import normalize_zip
from powerforecast.availability import select_vintages

def main():
    raw=ROOT/'data/raw/ercot_forecast_samples';records=json.loads((raw/'manifest.json').read_text())
    ledger=pd.concat([normalize_zip(raw/r['file'],r) for r in records],ignore_index=True)
    cutoff=ledger.available_at_utc.max()+pd.Timedelta(seconds=1)
    future=ledger[ledger.delivery_start_utc>cutoff]
    common=set.intersection(*(set(g.delivery_start_utc) for _,g in future.groupby('feature')))
    if future.feature.nunique()!=3 or not common:raise ValueError('No shared future horizon')
    requests=future[future.delivery_start_utc.isin(common)][['delivery_start_utc','feature','location']].copy()
    requests['issue_at_utc']=cutoff
    admitted=select_vintages(requests,ledger)
    proxy=admitted.pivot(index='delivery_start_utc',columns='feature',values='value').reset_index()
    proxy['issue_at_utc']=cutoff
    proxy['residual_load_potential_proxy_mw']=proxy.load_forecast_mw-proxy.wind_forecast_mw-proxy.solar_forecast_mw
    proxy['interpretation']='Load forecast minus uncurtailed renewable potential; not realized net load or a historical price backtest.'
    # Optional outputs live outside the hashed evidence snapshot.
    out=ROOT/'reruns/published_forecasts';out.mkdir(parents=True,exist_ok=True)
    ledger.to_parquet(out/'forecast_ledger.parquet',index=False)
    proxy.to_csv(out/'current_residual_load_proxy.csv',index=False)
    print(json.dumps({'sample_rows':len(ledger),'shared_future_hours':len(proxy),
        'demonstration_asof_cutoff':str(cutoff),'historical_vintage_certified':False,
        'use':'schema/as-of demonstration only; no models fitted'},indent=2))
if __name__=='__main__':main()
