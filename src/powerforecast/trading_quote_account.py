"""Fast integer-MW research account for directional or two-sided DA orders.

DA clears later; RT settles later still. Predecision reserve covers every
submitted hour and never uses realized clearing prices to set quantity.
"""
import numpy as np
import pandas as pd


def account_replay(frame,*,cost=1.,capital=10000000.,stress_high=9000.,granularity=1.,symmetric=False):
    f=frame.sort_values(['delivery_date','hour_ending']).reset_index(drop=True).copy()
    if cost<0 or capital<=0 or stress_high<=0 or granularity<=0:raise ValueError('Invalid account settings')
    dates=pd.to_datetime(f.delivery_date);issues=pd.to_datetime(f.issue_at_utc,utc=True)
    if not (pd.to_datetime(f.delivery_start_utc,utc=True)>issues).all():raise ValueError('Late forecast')
    groups=list(f.groupby('delivery_date',sort=True).indices.items())
    arrays={c:f[c].to_numpy() for c in ['hour_ending','rt_price_usd_mwh','da_actual',*(['buy_limit','sell_limit'] if symmetric else ['order_mw','limit_usd_mwh','filled_mw'])]}
    issue_values=issues.to_numpy()
    quote_enabled=f['quote_enabled'].to_numpy(dtype=bool) if 'quote_enabled' in f else np.ones(len(f),dtype=bool)
    n=len(f);sized_order=np.zeros(n);sized_fill=np.zeros(n);net=np.zeros(n);rows=[]
    balance=capital;peak=capital;pending=[]
    for day,ix in groups:
        day=pd.Timestamp(day)
        if len(ix)!=16 or not np.array_equal(arrays['hour_ending'][ix],np.arange(7,23)):raise ValueError('Incomplete peak block')
        issue=issues.iloc[ix[0]]
        if not np.all(issue_values[ix]==issue_values[ix[0]]):raise ValueError('Multiple decision clocks')
        due=[event for event in pending if event['cash_at']<=issue]
        for event in due:balance+=event['pnl'];peak=max(peak,balance)
        pending=[event for event in pending if event['cash_at']>issue]
        reserved=sum(event['reserve'] for event in pending)
        if symmetric:
            bid=arrays['buy_limit'][ix];ask=arrays['sell_limit'][ix]
            if not (np.isfinite(bid).all() and np.isfinite(ask).all() and (bid<ask).all()):raise ValueError('Invalid two-sided quotes')
            unit=np.maximum(np.maximum(bid+250.,0.)+5.,np.maximum(stress_high-ask,0.)+5.).sum()
            # Quote decisions do not depend on which side will clear.
            direction=np.where(arrays['da_actual'][ix]<bid,1.,np.where(arrays['da_actual'][ix]>ask,-1.,0.))
            active=bool(quote_enabled[ix].all())
        else:
            order=arrays['order_mw'][ix];limit=arrays['limit_usd_mwh'][ix];active=bool(np.any(order!=0))
            loss=np.where(order>0,np.maximum(limit+250.,0.)+5.,np.maximum(stress_high-limit,0.)+5.)
            unit=float(loss[order!=0].sum());direction=arrays['filled_mw'][ix]
        available=max(balance-reserved,0.)
        budget=min(.02*max(balance,0.),max(.1*max(balance,0.)-reserved,0.),available)
        q=min(1.,budget/unit) if unit>0 else 1.
        q=np.floor((max(q,0.)+1e-12)/granularity)*granularity
        if not active or balance<.9*peak:q=0.
        filled=q*direction
        payoff=filled*(arrays['rt_price_usd_mwh'][ix]-arrays['da_actual'][ix])-np.abs(filled)*cost
        reserve=q*unit
        cash_at=(day+pd.Timedelta(days=7,hours=12)).tz_localize('America/Chicago').tz_convert('UTC')
        if q>0:pending.append(dict(cash_at=cash_at,pnl=float(payoff.sum()),reserve=reserve))
        sized_fill[ix]=filled;net[ix]=payoff
        sized_order[ix]=q if symmetric else q*arrays['order_mw'][ix]
        rows.append(dict(delivery_date=day,issue_at_utc=issue,net_pnl=float(payoff.sum()),filled_mwh=float(np.abs(filled).sum()),submitted_mw=q,
            submitted_stress=reserve,previous_reserved_stress=reserved,cash_before_order=balance,available_risk_budget=budget,cash_available_at_utc=cash_at,
            gross_pnl=float((filled*(arrays['rt_price_usd_mwh'][ix]-arrays['da_actual'][ix])).sum())))
    f['sized_order_mw']=sized_order;f['sized_filled_mw']=sized_fill;f['sized_net_pnl']=net
    return f,pd.DataFrame(rows)
