import numpy as np
import pandas as pd
import pytest

from powerforecast.next_day_trading import auction_replay, validate_quotes, contract_replay, QUOTE_COLUMNS


def example():
    return pd.DataFrame(dict(delivery_date=pd.to_datetime(['2025-02-01']*2),
        predicted_spread=[10.,10.],predicted_rt=[35.,35.],da_actual=[20.,40.],
        rt_price_usd_mwh=[30.,10.]))


def test_orders_do_not_see_future_prices_and_unfilled_hours_have_no_profit():
    frame = example()
    ledger, daily = auction_replay(frame,2.)
    assert ledger.order_mw.tolist() == [1.,1.]
    assert ledger.filled_mw.tolist() == [1.,0.]
    assert daily.net_pnl.sum() == 9.
    frame['da_actual'] = 5000.
    frame['rt_price_usd_mwh'] = -200.
    changed, _ = auction_replay(frame,2.)
    np.testing.assert_array_equal(changed.order_mw,ledger.order_mw)
    np.testing.assert_array_equal(changed.limit_usd_mwh,ledger.limit_usd_mwh)
    assert changed.net_pnl.sum() == 0.


def test_fee_sensitivity_keeps_same_orders_and_fills():
    a, _ = auction_replay(example(),2.,cost=1.)
    b, _ = auction_replay(example(),2.,cost=5.)
    np.testing.assert_array_equal(a.filled_mw,b.filled_mw)
    assert a.net_pnl.sum()-b.net_pnl.sum() == 4.


def test_no_trade_and_losses_are_retained():
    frame = example()
    frame.predicted_spread = -1.
    ledger, daily = auction_replay(frame,2.)
    assert ledger.filled_mw.sum() == daily.net_pnl.sum() == 0.
    frame.predicted_spread = 100.
    frame.rt_price_usd_mwh = -20.
    _, daily = auction_replay(frame,2.)
    assert daily.net_pnl.sum() < 0.


def test_empty_contract_template_is_not_a_backtest():
    with pytest.raises(ValueError,match='Missing actual executable'):
        validate_quotes(pd.DataFrame(columns=QUOTE_COLUMNS))


def test_contract_quotes_reject_future_received_price():
    row = dict.fromkeys(QUOTE_COLUMNS, 1.)
    row.update(security_id='ERA-dated-example',exchange_code='ERA',delivery_date='2025-02-02',
        forecast_at_utc='2025-02-01T15:00Z',quote_at_utc='2025-02-01T15:00:00Z',
        received_at_utc='2025-02-01T15:00:02Z',order_at_utc='2025-02-01T15:00:01Z',
        settlement_published_at_utc='2025-02-03T15:00Z',bid=29.,ask=30.,source='test fixture')
    with pytest.raises(ValueError,match='future information'):
        validate_quotes(pd.DataFrame([row]))


def test_sell_settlement_sign_and_fees():
    f = example()
    f.predicted_spread = -10.
    f.predicted_rt = 10.
    ledger, daily = auction_replay(f,2.,side='sell')
    assert ledger.filled_mw.tolist() == [-1.,-1.]
    # DA-RT = -10 + 30; two cleared MWh cost $2.
    assert daily.net_pnl.sum() == 18.


def test_actual_contract_payoff_is_16_mwh_and_margin_risk_gate():
    row = dict.fromkeys(QUOTE_COLUMNS,1.)
    row.update(security_id='ERA-dated-test',exchange_code='ERA',delivery_date='2025-02-02',
        forecast_at_utc='2025-02-01T15:00Z',quote_at_utc='2025-02-01T15:00:01Z',
        received_at_utc='2025-02-01T15:00:02Z',order_at_utc='2025-02-01T15:00:03Z',
        settlement_published_at_utc='2025-02-04T15:00Z',bid=29.,ask=30.,
        cash_settled_at_utc='2025-02-12T15:00Z',
        predicted_rt_peak=50.,final_settlement=45.,margin_per_lot=5000.,roundtrip_fee_per_lot=2.,
        source='synthetic unit-test fixture only')
    q = pd.DataFrame([row])
    result = contract_replay(q,capital=500000.)
    assert result.lots.iloc[0] == 1
    assert result.net_pnl.iloc[0] == 16.*15.-2.
    # Insufficient stressed capital must not result in a trade.
    assert contract_replay(q,capital=100000.).lots.iloc[0] == 0


def test_risk_halt_does_not_see_yesterdays_unfinished_delivery_day():
    f = pd.concat([example().iloc[:1]]*3,ignore_index=True)
    f.delivery_date = pd.date_range('2025-02-01',periods=3)
    f.rt_price_usd_mwh = [-20000.,30.,30.]
    orders, daily = auction_replay(f,2.)
    # Day 2 is decided on day 1 morning: day 1's loss is not known yet.
    assert orders.order_mw.tolist() == [1.,1.,0.]
    assert daily.risk_halted.tolist() == [False,False,True]


def test_shared_account_proposals_do_not_apply_legacy_small_account_stop():
    # An external account must receive later proposals after a loss, then
    # decide using its own capital/risk rules. Standalone behavior is retained.
    f = pd.concat([example().iloc[:1]]*3,ignore_index=True)
    f.delivery_date = pd.date_range('2025-02-01',periods=3)
    f.rt_price_usd_mwh = [-20000.,30.,30.]
    legacy,_ = auction_replay(f,2.)
    proposals,daily = auction_replay(f,2.,manage_account=False)
    assert legacy.order_mw.tolist() == [1.,1.,0.]
    assert proposals.order_mw.tolist() == [1.,1.,1.]
    assert proposals.proposal_only.all()
    assert not daily.risk_halted.any()


def test_cash_not_reused_at_publication_or_skipped_order():
    row = dict.fromkeys(QUOTE_COLUMNS,1.)
    row.update(security_id='ERA-1',exchange_code='ERA',delivery_date='2025-02-02',
        forecast_at_utc='2025-02-01T15:00Z',quote_at_utc='2025-02-01T15:00:01Z',
        received_at_utc='2025-02-01T15:00:02Z',order_at_utc='2025-02-01T15:00:03Z',
        settlement_published_at_utc='2025-02-03T15:00Z',cash_settled_at_utc='2025-02-12T15:00Z',
        bid=29.,ask=30.,predicted_rt_peak=50.,final_settlement=45.,margin_per_lot=5000.,
        roundtrip_fee_per_lot=2.,source='synthetic accounting fixture')
    rows = [row]
    for n,day in enumerate(['2025-02-04','2025-02-05','2025-02-13'],start=2):
        r = row.copy()
        delta = pd.Timestamp(day)-pd.Timestamp('2025-02-01')
        r['security_id'] = f'ERA-{n}'
        r['delivery_date'] = str(pd.Timestamp(row['delivery_date'])+delta)[:10]
        for col in ['forecast_at_utc','quote_at_utc','received_at_utc','order_at_utc',
                    'settlement_published_at_utc','cash_settled_at_utc']:
            r[col] = pd.Timestamp(row[col])+delta
        rows.append(r)
    result = contract_replay(pd.DataFrame(rows),capital=500000.)
    assert result.lots.tolist() == [1,0,0,1]
    assert result.equity_before.tolist() == [500000.,500000.,500000.,500238.]


def test_short_stress_budget_uses_submitted_exposure_before_fill():
    f = pd.concat([example().iloc[:1]]*16,ignore_index=True)
    f.predicted_spread = -10.
    f.predicted_rt = 10.
    low, _ = auction_replay(f,2.,side='sell',capital=100000.,enforce_stress=True)
    high, _ = auction_replay(f,2.,side='sell',capital=4100000.,enforce_stress=True)
    assert low.order_mw.abs().sum() == 0.
    assert high.order_mw.abs().sum() == 16.
    f.da_actual = 10000.  # Changing tomorrow's price cannot change the risk gate.
    other, _ = auction_replay(f,2.,side='sell',capital=100000.,enforce_stress=True)
    assert other.order_mw.abs().sum() == 0.
