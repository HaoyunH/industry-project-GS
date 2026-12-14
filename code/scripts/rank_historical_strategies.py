"""Rank alternative saved strategies on one common post-startup daily cohort."""
from pathlib import Path
import pandas as pd
from powerforecast.trading_performance import daily_sharpe
from powerforecast.trading_sizing import metrics


def main():
    root=Path(__file__).resolve().parents[2]/'output/trading_physical_history'
    source=pd.read_csv(root/'strategy_metrics.csv')
    rows=[]
    for window,group,model,style in source[['window','group','model','style']].drop_duplicates().itertuples(index=False,name=None):
        daily=pd.read_csv(root/f'ledgers/{window}/{group}/{model}/{style}_daily.csv',parse_dates=['delivery_date'])
        daily=daily.loc[daily.delivery_date.dt.year.ge(2013)].copy()
        rows.append(dict(window=window,group=group,model=model,style=style,
                         **metrics(daily),**daily_sharpe(daily,capital=10000000.)))
    result=pd.DataFrame(rows).sort_values('sharpe_active_daily_annualized',ascending=False)
    result.to_csv(root/'sharpe_rankings_2013_onward.csv',index=False)
    print(result[['model','group','window','style','sharpe_active_daily_annualized']].head(10).to_string(index=False))


if __name__=='__main__':main()
