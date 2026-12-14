"""Verify saved matched cohorts, label cutoffs, fees and model parity."""
import json,hashlib
from pathlib import Path
import pandas as pd,numpy as np
B=Path(__file__).resolve().parents[2];R=B/'output/trading_physical_comparison';f=pd.read_parquet(R/'panel.parquet');m=pd.read_csv(R/'strategy_metrics.csv');a=pd.read_csv(R/'forecast_metrics.csv')
assert len(m)==324 and len(a)==54
assert f.delivery_start_utc.is_unique
tr=f.split.eq('train');va=f.split.eq('validation');te=f.split.eq('test')
assert f.loc[tr,'label_ready_utc'].max()<=f.loc[va,'issue_at_utc'].min()
assert f.loc[va,'label_ready_utc'].max()<=f.loc[te,'issue_at_utc'].min()
price=pd.read_parquet(R/'prices_calendar_features.parquet')
for group in ['plus_physical','plus_supply_buffer']:
 x=pd.read_parquet(R/f'{group}_features.parquet');pd.testing.assert_frame_equal(x[list(price)],price)
reference=None
for folder in sorted((R/'models').glob('*__*')):
 p=pd.read_parquet(folder/'predictions.parquet');keys=p[['delivery_start_utc','rt_price_usd_mwh','da_actual','split']]
 if reference is None:reference=keys
 else:pd.testing.assert_frame_equal(keys,reference)
 for style in ['hourly','daily_average']:
  d=pd.read_csv(folder/f'{style}_daily.csv');o=pd.read_parquet(folder/f'{style}_orders.parquet')
  assert np.allclose(d.gross_pnl-d.filled_mwh,d.net_pnl)
  assert np.allclose(o.sized_filled_mw*(o.rt_price_usd_mwh-o.da_actual)-o.sized_filled_mw.abs(),o.sized_net_pnl)
  assert np.isin(o.sized_filled_mw,[-1,0,1]).all()
  assert np.isclose(d.net_pnl.sum(),o.sized_net_pnl.sum())
n=pd.read_parquet(R/'ercot_vintages/admitted_next_day_inputs.parquet')
for v in ['load','wind','solar']:
 assert (n[v+'_available_at']<=n.issue_at_utc).all()
 assert (n.issue_at_utc-n[v+'_available_at']<=pd.Timedelta(hours=3)).all()
assert n.delivery_date.nunique()==13 and len(n)==312
q={'status':'passed','matched_fitted_versions':27,'fitted_targets':54,'strategy_metrics_rows':len(m),'forecast_metrics_rows':len(a),'test_days_2025':f.loc[te&f.delivery_date.dt.year.eq(2025)].delivery_date.nunique(),'test_days_2026':f.loc[te&f.delivery_date.dt.year.eq(2026)].delivery_date.nunique(),'native_substitution_days':13,'checks':['identical rows and targets across feature sets','training and validation labels before next issue cutoff','price features identical across groups','fixed-position cost arithmetic and ledger parity','1MW maximum integer fills','ERCOT reports available before decisions with declared delay'],'source_sha256':{str(p.relative_to(B)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [R/'panel.parquet',R/'strategy_metrics.csv',R/'forecast_metrics.csv',B/'code/powerforecast/trading_physical_comparison.py',B/'code/powerforecast/trading_ercot_input_check.py']}}
(R/'verification.json').write_text(json.dumps(q,indent=2)+'\n');print(json.dumps(q,indent=2))
