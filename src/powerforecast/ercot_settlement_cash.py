"""Reconstruct synthetic trade invoices on ERCOT's published settlement calendar.

Uses actual calendar dates and separate DA/RT legs, netted by invoice. Prices
are the saved settlement archive, not recovered initial-statement vintages.
No percentage limits or9kstresscollateral; no hypotheticalcreditisclaimedactual.
"""
from pathlib import Path
import json,math
import numpy as np,pandas as pd
B=Path(__file__).resolve().parents[2];OUT=B/'output/ercot_credit_actual';SRC=OUT/'sources'


def calendar():
    c=pd.read_parquet(SRC/'settlement_calendar.parquet');inv=c[c.SETTLEMENTTYPE.eq('SETTLEMENT_INVOICE')].copy()
    inv=inv[['INVOICEDATE','INVOICEDUEDATE','INVOICEPAYOUTDATE']];assert inv.INVOICEDATE.is_unique
    parts=[]
    for kind in ['DAM','RTM_INITIAL']:
        x=c[c.SETTLEMENTTYPE.eq(kind)].drop(columns=['INVOICEDUEDATE','INVOICEPAYOUTDATE']).merge(inv,on='INVOICEDATE',validate='many_to_one',how='left');x['delivery_date']=pd.to_datetime(x.OPERATINGDATE,format='%d-%b-%Y');parts.append(x)
    f=pd.concat(parts);f.to_csv(OUT/'calendar_DA_RT_dates.csv',index=False);return f,inv


def cash_replay(orders,cal):
    buy=orders.filled_mw.to_numpy();orders=orders.copy()
    orders['da_cash']=-buy*orders.da_actual.to_numpy()-np.abs(buy)
    orders['rt_cash']=buy*orders.rt_price_usd_mwh.to_numpy()
    days=orders.groupby('delivery_date').agg(da_cash=('da_cash','sum'),rt_cash=('rt_cash','sum'),filled_mwh=('filled_mw',lambda x:float(x.abs().sum())))
    legs=[]
    for kind,column in [('DAM','da_cash'),('RTM_INITIAL','rt_cash')]:
        x=days[[column]].reset_index().merge(cal[cal.SETTLEMENTTYPE.eq(kind)],on='delivery_date',validate='one_to_one',how='left');assert x.INVOICEDUEDATE.notna().all() and x.INVOICEPAYOUTDATE.notna().all()
        x['cash']=x[column];legs.append(x[['delivery_date','SETTLEMENTTYPE','POSTDATE','INVOICEDATE','INVOICEDUEDATE','INVOICEPAYOUTDATE','cash']])
    legs=pd.concat(legs,ignore_index=True)
    invoices=legs.groupby('INVOICEDATE',as_index=False).agg(cash=('cash','sum'),INVOICEDUEDATE=('INVOICEDUEDATE','first'),INVOICEPAYOUTDATE=('INVOICEPAYOUTDATE','first'))
    invoices['payment_date']=pd.to_datetime(np.where(invoices.cash<0,invoices.INVOICEDUEDATE,invoices.INVOICEPAYOUTDATE))
    invoices['payment_at_utc']=(invoices.payment_date+pd.Timedelta(hours=17)).dt.tz_localize('America/Chicago').dt.tz_convert('UTC')
    invoices['priority']=np.where(invoices.cash<0,0,1)
    invoices=invoices.sort_values(['payment_at_utc','priority','INVOICEDATE']).reset_index(drop=True)
    invoices['cumulative_cash_zero_start']=invoices.cash.cumsum();assert np.isclose(invoices.cash.sum(),days[['da_cash','rt_cash']].sum().sum())
    return days,legs,invoices


def run():
    cal,inv=calendar();rows=[]
    variants=[('LightGBM','lightgbm_rule'),('Weekday/hour median','supervised_median_weekday4'),('Recent-hour median','median_rule')]
    for label,name in variants:
        orders=pd.read_parquet(B/f'output/trading_funding_no_percentage_caps/{name}_all_proposals.parquet');d,legs,invoices=cash_replay(orders,cal)
        invoices.to_csv(OUT/f'{name}_invoices.csv',index=False);legs.to_csv(OUT/f'{name}_DA_RT_legs.csv',index=False);d.to_csv(OUT/f'{name}_cash_by_delivery.csv')
        zero=invoices.cumulative_cash_zero_start;ix=zero.idxmin();first=invoices.loc[zero.lt(0)].head(1)
        rows.append(dict(model=label,minimum_cash_only=math.ceil(max(0.,-zero.min())),precise_cash_only=max(0.,-zero.min()),minimum_zero_start_cash=float(zero.min()),minimum_cash_at=str(invoices.payment_at_utc.iloc[ix]),first_negative_cash_at=str(first.payment_at_utc.iloc[0]) if len(first) else None,negative_cash_events=int(zero.lt(0).sum()),net_pnl=float(invoices.cash.sum()),hypothetical_cash_security_floor_200k=math.ceil(200000+max(0.,-zero.min()))))
        print(label,'cashonly',rows[-1]['minimum_cash_only'],'min_at',rows[-1]['minimum_cash_at'],flush=True)
    pd.DataFrame(rows).to_csv(OUT/'cash_summary.csv',index=False)
    protocol=dict(calendar='Official NP9-598 report11116, downloaded latest CSVandXML with2010–2028calendar. Separate DAMandRTM_INITIAL statement invoice dates joined to SETTLEMENT_INVOICE dueandpayout dates.',
      cash='DAcash=-signedfilledMW*DAprice; RTcash=signedfilledMW*RTprice. Fee1USD/MWhattachedDAleg. Netalllegs on eachinvoice date, debitspaidduedate17Central,creditspaidpayoutdate17Central. Same-daydebitsbeforecredits.',
      trade_scope='2015–Dec3,2026,allmodelproposalsrestored,max1MW/hour; savedmodelsandvalidationchoicesunchanged. No percentageconstraints/drawdownstop.',
      known_gaps=['No actual participant initial/final/resettlement amount vintages; archived final prices assigned to initial statements, future revisioncashnotmodeled','Publishedcalendarisschedule,notproofthatparticipantbankpaymentsoccurred','No actualQSEadministrative/uplift/interestorbrokerfees; researchvariablecost1USD/MWh','Cashonlyfloorisnotcreditcollateral','ExactTPErequireshistoricalICEbasedRFAF/DFAF,participantreportsandrulesinforce'],
      current_rules='Downloaded officialDec1,2026Sections4,9,16. IA200kfornonCRRcounterparty; ACLIRF10%isregulatoryfactor,notremovedresearchallocationcap. TradeonlyIMCE=DASWCAP*50*9%; notfixed22.5kthroughouthistory.')
    (OUT/'cash_protocol.json').write_text(json.dumps(protocol,indent=2))

if __name__=='__main__':run()
