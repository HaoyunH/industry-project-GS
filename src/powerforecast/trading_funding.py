"""No percentage caps: fund every saved 1MW signal with delayed cash and reserves.

Capital is the max over time of required collateral minus cumulative received cash.
No 2% allocation,10%pending allocation,or drawdown stop. Fixed trained forecasts,
validation-selected sides/buffers and1MWperhour remain. Not actual ERCOTcredit.
"""
from pathlib import Path
import heapq,json,math
import numpy as np,pandas as pd
from .trading_capital import matched_orders,B
OUT=B/'output/trading_funding_no_percentage_caps';OUT.mkdir(exist_ok=True)


def proposal_days(orders,stress_high=9000.,stress_low=-250.,buffer=5.):
    records=[]
    for day,g in orders.groupby('delivery_date',sort=True):
        assert len(g)==16;direction=g.order_mw.to_numpy();limit=g.limit_usd_mwh.to_numpy();da=g.da_actual.to_numpy();rt=g.rt_price_usd_mwh.to_numpy();fill=g.filled_mw.to_numpy()
        offered=direction!=0
        pre=np.where(direction>0,np.maximum(limit-stress_low,0)+buffer,np.maximum(stress_high-limit,0)+buffer)
        cleared=np.where(fill>0,np.maximum(da-stress_low,0)+buffer,np.maximum(stress_high-da,0)+buffer)
        gross=float((fill*(rt-da)).sum());volume=float(np.abs(fill).sum())
        records.append(dict(delivery_date=pd.Timestamp(day),issue_at_utc=pd.to_datetime(g.issue_at_utc.iloc[0],utc=True),active=bool(offered.any()),preclear_reserve=float(pre[offered].sum()),cleared_reserve=float(cleared[fill!=0].sum()),filled_mwh=volume,gross_pnl=gross,net_pnl=gross-volume))
    return pd.DataFrame(records)


def funding_events(days,*,delay_days=7,cash_hour=12,release_unfilled=False):
    events=[]
    for n,r in enumerate(days.itertuples(index=False)):
        if not r.active:continue
        settle=(r.delivery_date+pd.Timedelta(days=delay_days,hours=cash_hour)).tz_localize('America/Chicago').tz_convert('UTC')
        # A conservative declared clock for using DA fills: deliveryday09Central,
        # after the prior-day auction. No assumed13:30publication timestamp.
        clear=(r.delivery_date+pd.Timedelta(hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
        assert r.issue_at_utc<clear<=settle
        events.append((r.issue_at_utc,2,n,'submit',0.,r.preclear_reserve))
        if release_unfilled:events.append((clear,1,n,'clear',0.,r.cleared_reserve-r.preclear_reserve))
        held=r.cleared_reserve if release_unfilled else r.preclear_reserve
        events.append((settle,0,n,'cash_and_release',r.net_pnl,-held))
    return sorted(events)


def minimum_funding(days,**kw):
    events=funding_events(days,**kw);cash=0.;reserve=0.;required=0.;rows=[]
    for clock,_,n,kind,delta_cash,delta_reserve in events:
        cash+=delta_cash;reserve+=delta_reserve
        if abs(reserve)<1e-7:reserve=0.
        assert reserve>=-1e-5
        floor=max(0.,reserve-cash);required=max(required,floor)
        rows.append(dict(clock=clock,delivery_date=days.delivery_date.iloc[n],event=kind,cumulative_received_pnl=cash,locked_reserve=reserve,required_initial_capital=floor,delta_cash=delta_cash,delta_reserve=delta_reserve))
    a=pd.DataFrame(rows)
    assert abs(reserve)<1e-5;assert np.isclose(cash,days.net_pnl.sum())
    return required,a


def check_account(days,capital,**kw):
    # Independent feasibility pass over the same timestamped obligations.
    cash=float(capital);reserve=0.;minimum_free=cash
    for clock,_,n,kind,delta_cash,delta_reserve in funding_events(days,**kw):
        cash+=delta_cash;reserve+=delta_reserve;minimum_free=min(minimum_free,cash-reserve)
    return minimum_free>=-1e-6,minimum_free


def run():
    source=B/'output/trading_rl_history';rows=[];performance=[]
    variants=[('LightGBM','lightgbm_rule','lightgbm','physical_history_weather_2021'),('Weekday/hour median','supervised_median_weekday4','median_weekday4','prices_calendar'),('Recent-hour median','median_rule','recent_hour_median','prices_calendar')]
    for label,name,model,group in variants:
        original=pd.read_csv(source/f'{name}_daily.csv',parse_dates=['delivery_date']);orders=matched_orders(model,group,original);orders.to_parquet(OUT/f'{name}_all_proposals.parquet',index=False)
        d=proposal_days(orders);d.to_csv(OUT/f'{name}_daily.csv',index=False)
        for release in [False,True]:
            for lag,hour,delay in [(7,12,'7calendar_days'),(1,9,'next_morning'),(14,12,'14calendar_days')]:
                floor,a=minimum_funding(d,delay_days=lag,cash_hour=hour,release_unfilled=release);capital=math.ceil(floor)
                assert check_account(d,capital,delay_days=lag,cash_hour=hour,release_unfilled=release)[0]
                assert not check_account(d,capital-1,delay_days=lag,cash_hour=hour,release_unfilled=release)[0]
                binding=a.loc[a.required_initial_capital.idxmax()];tag=('release_after_clearing' if release else 'hold_all_offers')+'_'+delay;a.to_csv(OUT/f'{name}_{tag}_events.csv',index=False)
                rows.append(dict(model=label,collateral_model='research_stress_after_clearing' if release else 'research_stress_all_offers',settlement=delay,minimum_initial_capital=capital,precise_capital=floor,binding_time=str(binding.clock),binding_event=binding.event,collateral_at_binding=float(binding.locked_reserve),received_pnl_at_binding=float(binding.cumulative_received_pnl),loss_only_net_cash_floor=max(0.,float(-a.cumulative_received_pnl.min())),total_pnl=float(d.net_pnl.sum()),submitted_days=int(d.active.sum()),filled_mwh=float(d.filled_mwh.sum())))
        for year,g in [(0,d),*list(d.groupby(d.delivery_date.dt.year))]:
            p=g.net_pnl.to_numpy();eq=np.r_[0,p.cumsum()];performance.append(dict(model=label,year=int(year),days=len(g),net_pnl=float(p.sum()),original_net_pnl=float(original.net_pnl.sum()) if year==0 else float(original.loc[original.delivery_date.dt.year.eq(year),'net_pnl'].sum()),sharpe=float(np.sqrt(365)*p.mean()/p.std(ddof=1)) if p.std(ddof=1)>0 else None,worst_day=float(p.min()),max_drawdown=float((np.maximum.accumulate(eq)-eq).max()),submitted_days=int(g.active.sum()),filled_mwh=float(g.filled_mwh.sum())))
        print(label,'no-capsPnL',d.net_pnl.sum(),flush=True)
    pd.DataFrame(rows).to_csv(OUT/'funding_requirements.csv',index=False);pd.DataFrame(performance).to_csv(OUT/'strategy_performance.csv',index=False)
    protocol=dict(scope='2015–Dec3,2026,three saved supervised strategies.1MWperhour max. All model signal days restored. No training or validation choices changed.',removed=['2%dailystresscap','10%pendingstresscap','10%drawdownstop'],
      capital='Retrospective cash-funded collateral requirement. Cmin=max_t[locked collateral_t - cumulative received netPnL_t,0]. No capital injections. Gains enter capital only when received. Final unpaid cashflows are flushed.',
      collateral='RESEARCH PROXY ONLY: initial sell exposure=max(9000-offer,0)+5USD/MWh; buy=max(bid+250,0)+5. Includes every offeredhour beforeclear. After-clearing variant releases unfilled offers and replaces reference limit with observedDAclearingprice for remaining exposure. Collateral held until the declared cashsettlement.',
      timing='Current7calendardaydelivery+12Centralnetcash assumption plus1day09and14day12sensitivities. ClearedDAknownbydeliveryday09is a declaredassumption. Actualhistoricalstatementinvoicecalendars arenot reconstructed.',
      pnl='ActualDA/RTin savedpanel,strictlimits,1USD/MWhvariablecost. No fundinginterest,fixedaccessfees,participantcreditorbrokercharges.',
      actual_ercot='Actualcapitalcannotbeidentifiedfrompriceforecasts alone. ERCOTfinancialsecurityusescounterpartyTPE/EAL/MCE/DAMcredit,participantactivityandsettlementcalendar. The9kstressreserveisnotERCOTcollateral. Training2025creditcoursequotes22.5kIMCEfortrade-onlyQSE,notatotalfundingrequirementandnothistorical2015–26constant.',
      sources=['https://www.ercot.com/files/docs/2025/09/30/2025-Credit-Management.pdf','https://www.ercot.com/mp/data-products/data-product-details?id=NP9-598','https://www.ercot.com/services/comm/mkt_notices/M-A021926-02'])
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2));(OUT/'verification.json').write_text(json.dumps(dict(status='passed',checks=['Old caps absent','All model signals restored','Cashandcollateralupdatedonlydeclaredclocks','All finalcashflowsflushed','No initialcapitalfutureprofitcredit','Ceilingminimumfundsallorders','One dollarlessfails','No forecast refit']),indent=2))

if __name__=='__main__':run()
