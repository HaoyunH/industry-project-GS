"""Retrospective capital required to preserve recorded 1MW trading paths.

This is a simulator-policy requirement, not ERCOT collateral or minimum margin.
The capital floor uses the full observed history solely as an ex-post diagnostic.
"""
from pathlib import Path
import heapq,json,math
import numpy as np,pandas as pd
B=Path(__file__).resolve().parents[2];OUT=B/'output/trading_capital';OUT.mkdir(exist_ok=True)


def capital_bounds(daily,*,delay_days=7,cash_hour=12):
    """Solve each affine funding inequality along the fixed accepted-order path."""
    d=daily.copy();d['delivery_date']=pd.to_datetime(d.delivery_date);d['issue_at_utc']=pd.to_datetime(d.issue_at_utc,utc=True);d=d.sort_values('issue_at_utc')
    pending=[];settled=0.;peak_settled=0.;rows=[];counter=0
    for row in d.itertuples(index=False):
        issue=row.issue_at_utc
        while pending and pending[0][0]<=issue:
            _,_,pnl,_=heapq.heappop(pending);settled+=pnl;peak_settled=max(peak_settled,settled)
        reserve=sum(e[3] for e in pending);active=float(row.submitted_mw)>0
        unit=float(row.submitted_stress) if active else 0.
        # B=C+settled, peakB=C+peak_settled. For 1MW accepted orders:
        # unit<=.02B; reserve+unit<=.1B; reserve+unit<=B;
        # B>=.9peakB. No credit for unreceived profit.
        bounds=dict(cash_solvency=max(0.,-settled),full_stress_reserve=max(0.,reserve+unit-settled))
        bounds['daily_2pct']=max(0.,unit/.02-settled) if active else 0.
        bounds['pending_10pct']=max(0.,(reserve+unit)/.1-settled) if active else 0.
        bounds['drawdown_10pct']=max(0.,9*peak_settled-10*settled) if active else 0.
        bounds['all_current_rules']=max(bounds.values())
        rows.append(dict(delivery_date=row.delivery_date,issue_at_utc=issue,submitted=active,settled_pnl=settled,pending_stress=reserve,new_stress=unit,**bounds))
        if active:
            cash=(row.delivery_date+pd.Timedelta(days=delay_days,hours=cash_hour)).tz_localize('America/Chicago').tz_convert('UTC')
            assert cash>issue;heapq.heappush(pending,(cash,counter,float(row.net_pnl),unit));counter+=1
    audit=pd.DataFrame(rows)
    # Final cash must remain nonnegative after every outstanding settlement too.
    while pending:
        _,_,pnl,_=heapq.heappop(pending);settled+=pnl
        final_bound=max(0.,-settled)
        if final_bound>audit.cash_solvency.max():audit.loc[len(audit)]=dict(delivery_date=pd.NaT,issue_at_utc=pd.NaT,submitted=False,settled_pnl=settled,pending_stress=0.,new_stress=0.,cash_solvency=final_bound,full_stress_reserve=final_bound,daily_2pct=0.,pending_10pct=0.,drawdown_10pct=0.,all_current_rules=final_bound)
    return audit


def matched_orders(model,group,ledger):
    root=B/'output/trading_physical_history';key=json.loads((root/'model_grid_design.json').read_text())['input_version'];parts=[]
    for year in range(2015,2027):
        q=pd.read_parquet(root/f'models/{key}/{year}/rolling_3y/{group}/predictions.parquet',filters=[('model','==',model)]);parts.append(q[q.split.eq('test')&q.hour_ending.between(7,22)])
    f=pd.concat(parts,ignore_index=True).merge(ledger[['delivery_date','side','buffer']],on='delivery_date',validate='many_to_one')
    buy=f.side.eq('buy');sell=f.side.eq('sell');f['order_mw']=np.where(buy,1.,np.where(sell,-1.,0.))
    f['limit_usd_mwh']=np.where(buy,np.clip(f.predicted_rt-f.buffer-1,-250,50),np.where(sell,np.maximum(f.predicted_rt+f.buffer+1,-50),0.))
    f['filled_mw']=f.order_mw*np.where(buy,f.da_actual<f.limit_usd_mwh,np.where(sell,f.da_actual>f.limit_usd_mwh,False))
    return f


def run():
    from .trading_quote_account import account_replay
    from .trading_performance import daily_sharpe
    root=B/'output/trading_rl_history';records=[];sensitivity=[]
    variants=[('LightGBM','lightgbm_rule','lightgbm','physical_history_weather_2021'),('Weekday/hour median','supervised_median_weekday4','median_weekday4','prices_calendar'),('Recent-hour median','median_rule','recent_hour_median','prices_calendar')]
    for label,name,model,group in variants:
        d=pd.read_csv(root/f'{name}_daily.csv',parse_dates=['delivery_date']);orders=matched_orders(model,group,d)
        _,reference=account_replay(orders);assert np.allclose(reference.net_pnl,d.net_pnl);assert np.array_equal(reference.submitted_mw,d.submitted_mw)
        for lag,hour,title in [(7,12,'current_7day'),(1,9,'next_morning'),(14,12,'14day')]:
            audit=capital_bounds(d,delay_days=lag,cash_hour=hour);audit.to_csv(OUT/f'{name}_{title}_bounds.csv',index=False)
            binding=audit.loc[audit.all_current_rules.idxmax()];minimum=float(audit.all_current_rules.max());rule=max(['daily_2pct','pending_10pct','drawdown_10pct','full_stress_reserve','cash_solvency'],key=lambda k:binding[k])
            records.append(dict(model=label,settlement=title,minimum_preserve_recorded_trades=minimum,whole_dollar_capital=math.ceil(minimum),binding_rule=rule,binding_delivery=str(binding.delivery_date),cash_loss_only=float(audit.cash_solvency.max()),full_stress_reserve_only=float(audit.full_stress_reserve.max()),daily_2pct_only=float(audit.daily_2pct.max()),drawdown_10pct_only=float(audit.drawdown_10pct.max()),peak_pending_plus_new_stress=float((audit.pending_stress+audit.new_stress).max()),original_pnl=float(d.net_pnl.sum())))
            if title=='current_7day':
                for c in [math.ceil(minimum),math.floor(minimum)-1]:
                    _,test=account_replay(orders,capital=c);same=np.array_equal(test.submitted_mw,d.submitted_mw)
                    assert same==(c>=minimum-1e-6),(label,c,minimum,same)
                for c in [100000,500000,1000000,2000000,5000000,7500000,8000000,9000000,math.ceil(minimum),10000000]:
                    _,test=account_replay(orders,capital=c)
                    sensitivity.append(dict(model=label,capital=c,net_pnl=float(test.net_pnl.sum()),submitted_days=int(test.submitted_mw.gt(0).sum()),filled_mwh=float(test.filled_mwh.sum()),same_trades=np.array_equal(test.submitted_mw,d.submitted_mw),**daily_sharpe(test,capital=c)))
        print(label,records[-3]['whole_dollar_capital'],records[-3]['binding_rule'],flush=True)
    pd.DataFrame(records).to_csv(OUT/'capital_requirements.csv',index=False);pd.DataFrame(sensitivity).to_csv(OUT/'capital_sensitivity.csv',index=False)
    protocol=dict(scope='Matched2015–Dec3,2026 LightGBM and two median variants. Same saved forecasts and validation-selected sides/buffers. No model retraining.',
      primary='Minimum ex-post initial capital preserving every original accepted1MWsubmission under all current simulator rules. Independent full-proposal account replay at ceiling minimum and just below it.',
      rules='2% daily stress budget,10% pending budget,10% settledcashdrawdownstop,fullreserve,integer1MW,$9000positive/$−250negative stress plus$5buffer. Cost$1/MWh.',
      settlement='Current netPnL credited delivery+7calendar days at12Central. Assumption, not the actual ERCOT invoice calendar.',
      sensitivity='Next-morning/14day bounds preserve original submissions and are conditional funding diagnostics, not new trading-strategy replays. Capital sensitivity replays all saved proposals under current7dayclock, changing admissible positions.',
      not_estimated='Actual ERCOT/QSEcredit/collateral, DA/RTseparatecashlegs, settlementrevisions, accessfees and fundinginterest. This is not a minimum legal or executable capital quote.')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2));(OUT/'verification.json').write_text(json.dumps(dict(status='passed',checks=['10mreplaymatchesoriginalPnLandpositions','Ceilingminimumreproducespositions','Belowminimumchangespositions','Cashreadyclockpreserved','Threevariants']),indent=2))

if __name__=='__main__':run()
