"""Actual saved trades, alternative cost scenarios; no tariff claim."""
from pathlib import Path
import numpy as np
import pandas as pd
from .trading_quote_account import account_replay
from .trading_performance import daily_sharpe
BASE=Path(__file__).resolve().parents[2]
OUT=BASE/'output/trading_cost_sensitivity'


def run():
    OUT.mkdir(exist_ok=True,parents=True);rows=[];frozen=[]
    paths=list((BASE/'output/trading_two_sided').glob('*_constant_1mw_orders.parquet'))
    paths+=list((BASE/'output/trading_ensemble').glob('*_orders.parquet'))
    for p in paths:
        name=p.stem.removesuffix('_constant_1mw_orders').removesuffix('_orders')
        source=pd.read_parquet(p)
        expected=source.sized_net_pnl.sum()
        # Ensemble agreement schedules cannot be replaced by a constant request.
        if p.parent.name=='trading_ensemble' and name!='family_mean':continue
        for cost in [0.,.25,.5,1.,2.,5.]:
            o,d=account_replay(source,cost=cost,capital=5000000.,stress_high=5000.,granularity=.01)
            if cost==1. and not np.isclose(d.net_pnl.sum(),expected,atol=1e-7):raise ValueError('Saved account parity failed '+name)
            for year,g in d.groupby(d.delivery_date.dt.year):
                active=g.loc[g.filled_mwh.gt(0)]
                rows.append(dict(model=name,year=int(year),cost=cost,net_pnl=float(g.net_pnl.sum()),filled_mwh=float(g.filled_mwh.sum()),
                    traded_days=len(active),hit_ratio=float(active.net_pnl.gt(0).mean()) if len(active) else np.nan,**daily_sharpe(g)))
        for year,g in source.groupby(source.delivery_date.dt.year):
            for scope,z in [('all',g),('excluding_jan25_26',g.loc[~g.delivery_date.isin(pd.to_datetime(['2026-01-25','2026-01-26']))])]:
                volume=z.sized_filled_mw.abs().sum();gross=(z.sized_filled_mw*(z.rt_price_usd_mwh-z.da_actual)).sum()
                frozen.append(dict(model=name,year=int(year),scope=scope,gross_pnl=float(gross),filled_mwh=float(volume),
                    break_even_variable_cost_per_mwh=float(gross/volume) if volume else np.nan,
                    interpretation='Fixed recorded cost1 exposures; gross/volume excludes access, financing, uplift and fixed fees'))
        print('Cost scenarios checked',name,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'account_replayed_costs.csv',index=False)
    pd.DataFrame(frozen).to_csv(OUT/'fixed_trade_break_even_cost.csv',index=False)
    print(pd.DataFrame(rows).loc[lambda z:z.model.eq('family_mean'),['model','year','cost','net_pnl']].to_string(index=False),flush=True)

if __name__=='__main__':run()
