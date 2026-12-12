import pandas as pd
import pytest

from powerforecast.ercot_settlement_cash import cash_replay


def test_invoice_netting_precedes_payment_date_selection():
    orders = pd.DataFrame({
        'delivery_date': pd.to_datetime(['2026-01-01', '2026-01-02']),
        'filled_mw': [-1., -1.], 'da_actual': [100., 100.],
        'rt_price_usd_mwh': [80., 80.],
    })
    cal = pd.DataFrame([
        {'delivery_date': day, 'SETTLEMENTTYPE': kind,
         'POSTDATE': '2026-01-05', 'INVOICEDATE': '2026-01-05',
         'INVOICEDUEDATE': '2026-01-07', 'INVOICEPAYOUTDATE': '2026-01-08'}
        for day in orders.delivery_date for kind in ['DAM', 'RTM_INITIAL']
    ])
    _, legs, invoices = cash_replay(orders, cal)
    assert len(legs) == 4
    assert len(invoices) == 1
    assert invoices.cash.iloc[0] == pytest.approx(38.)
    assert invoices.payment_date.iloc[0] == pd.Timestamp('2026-01-08')
    assert invoices.payment_at_utc.iloc[0].hour == 23


def test_negative_invoice_uses_debit_due_date():
    orders = pd.DataFrame({'delivery_date': pd.to_datetime(['2026-01-01']),
        'filled_mw': [1.], 'da_actual': [100.], 'rt_price_usd_mwh': [80.]})
    cal = pd.DataFrame([
        {'delivery_date': orders.delivery_date.iloc[0], 'SETTLEMENTTYPE': kind,
         'POSTDATE': '2026-01-05', 'INVOICEDATE': '2026-01-05',
         'INVOICEDUEDATE': '2026-01-07', 'INVOICEPAYOUTDATE': '2026-01-08'}
        for kind in ['DAM', 'RTM_INITIAL']])
    _, _, invoices = cash_replay(orders, cal)
    assert invoices.cash.iloc[0] == pytest.approx(-21.)
    assert invoices.payment_date.iloc[0] == pd.Timestamp('2026-01-07')


def test_missing_payment_calendar_rejected():
    orders = pd.DataFrame({'delivery_date': pd.to_datetime(['2026-01-01']),
        'filled_mw': [1.], 'da_actual': [100.], 'rt_price_usd_mwh': [80.]})
    cal = pd.DataFrame(columns=['delivery_date', 'SETTLEMENTTYPE', 'POSTDATE',
        'INVOICEDATE', 'INVOICEDUEDATE', 'INVOICEPAYOUTDATE'])
    cal['delivery_date'] = pd.to_datetime(cal.delivery_date)
    with pytest.raises(AssertionError):
        cash_replay(orders, cal)
