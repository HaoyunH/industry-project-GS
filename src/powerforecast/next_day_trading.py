"""Next-day auction research and strict dated-contract quote intake.

No trade execution, no use of realized tomorrow DA prices in order decisions.
Final-archive historical replay; NOT a certified live-performance claim.
"""
import argparse
import hashlib
import html
import json
from pathlib import Path

import torch  # Import before numerical extensions on the project Mac.
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .hourly_price_challengers import archive_series, market_features, physical_features, recent_shape

BASE = Path(__file__).resolve().parents[2]
OUT = BASE / 'output/next_day_trading'
THRESHOLDS = (0., 2., 5., 10., 20.)


def audit_inputs(f):
    issue = pd.to_datetime(f.issue_at_utc, utc=True)
    delivery = pd.to_datetime(f.delivery_start_utc, utc=True)
    if delivery.duplicated().any() or not (issue < delivery).all():
        raise ValueError('Duplicate delivery or forecast issued after delivery')
    for col in ('component_labels_available_at_utc', 'region_available_at_utc',
                'load_labels_available_at_utc', 'capacity_available_at_utc'):
        if col in f and not (pd.to_datetime(f[col], utc=True) <= issue).all():
            raise ValueError('Unavailable feature: ' + col)
    local = delivery.dt.tz_convert('America/Chicago')
    if not (issue.dt.tz_convert('America/Chicago').dt.hour == 9).all():
        raise ValueError('Expected previous-day 09:00 issuance')
    if not (local.dt.date.map(pd.Timestamp) - issue.dt.tz_convert('America/Chicago').dt.date.map(pd.Timestamp)).eq(pd.Timedelta(days=1)).all():
        raise ValueError('Expected next-day horizon')


def auction_replay(f, threshold, cost=1., capital=100000., side='buy', enforce_stress=False, manage_account=True):
    """1MW variable hourly buy bids; partial fills are explicitly permitted.

    A 50$/MWh maximum bid bounds purchase cost, but not all settlement risk.
    Cost is a scenario per cleared MWh, NOT an established participant tariff.
    Decisions are frozen; fills and settlement are observed only afterwards.
    """
    f = f.copy()
    expected = f.groupby('delivery_date').predicted_spread.transform('mean')
    # Freeze decisions at $1 assumed cost even in fee sensitivity scenarios.
    if side == 'buy':
        f['order_mw'] = (expected > threshold + 1.).astype(float)
        f['limit_usd_mwh'] = np.clip(f.predicted_rt - threshold - 1., -250., 50.)
        f['filled_mw'] = f.order_mw * (f.da_actual < f.limit_usd_mwh)
    elif side == 'sell':
        f['order_mw'] = -(expected < -threshold - 1.).astype(float)
        f['limit_usd_mwh'] = np.maximum(f.predicted_rt + threshold + 1., -50.)
        f['filled_mw'] = f.order_mw * (f.da_actual > f.limit_usd_mwh)
    else:
        raise ValueError('Unknown side')
    # Size using submitted limits, never future clearing prices or realized PnL.
    # 1MW granularity and -250/5000 settlement stresses are research assumptions.
    unit_loss = ((f.limit_usd_mwh+250.).clip(lower=0) if side == 'buy' else
                 (5000.-f.limit_usd_mwh).clip(lower=0)) + 5.
    day_risk = (f.order_mw.abs()*unit_loss).groupby(f.delivery_date).transform('sum')
    f['submitted_stress_loss'] = day_risk
    f['stress_eligible'] = day_risk.le(.02*capital)
    if enforce_stress:
        f.loc[~f.stress_eligible,['order_mw','filled_mw']] = 0.
    f['gross_pnl'] = f.filled_mw * (f.rt_price_usd_mwh - f.da_actual)
    f['fees_scenario'] = f.filled_mw.abs() * cost
    f['net_pnl'] = f.gross_pnl - f.fees_scenario
    daily = f.assign(absolute_fill=f.filled_mw.abs(),absolute_order=f.order_mw.abs()).groupby('delivery_date').agg(net_pnl=('net_pnl', 'sum'),
            gross_pnl=('gross_pnl','sum'), filled_mwh=('absolute_fill','sum'), ordered_mwh=('absolute_order','sum'))
    if not manage_account:
        # A downstream shared account owns all cash, reserves and loss stops.
        # Applying the legacy standalone $100k stop here would silently remove
        # proposals before the downstream $10m account ever sees them.
        f['proposal_only'] = True
        daily['risk_halted'] = False
        return f, daily.reset_index()
    # A D-1 09:00 decision cannot see the full D-1 day's eventual result.
    # Research readiness assumption: each delivery day's completed PnL becomes
    # usable the following day at 09:00 CT. This is not cash settlement.
    equity, high = capital, capital
    pending = []
    halted = False
    daily['risk_halted'] = False
    daily['risk_known_equity_at_order'] = capital
    for day, row in daily.iterrows():
        issued = (pd.Timestamp(day)-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
        if 'issue_at_utc' in f:
            issues = pd.to_datetime(f.loc[f.delivery_date.eq(day),'issue_at_utc'],utc=True).unique()
            if len(issues) != 1 or issues[0] != issued:
                raise ValueError('Inconsistent daily decision cutoff')
        matured = [event for event in pending if event[0] <= issued]
        for _, pnl in matured:
            equity += pnl
            high = max(high,equity)
            halted |= equity < .9*high
        pending = [event for event in pending if event[0] > issued]
        daily.loc[day,'risk_known_equity_at_order'] = equity
        if halted:
            daily.loc[day, ['net_pnl','gross_pnl','filled_mwh','ordered_mwh']] = 0.
            daily.loc[day, 'risk_halted'] = True
            f.loc[f.delivery_date.eq(day), ['order_mw','filled_mw','gross_pnl','fees_scenario','net_pnl']] = 0.
        available = (pd.Timestamp(day)+pd.Timedelta(days=1,hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
        pending.append((available,float(daily.loc[day,'net_pnl'])))
    daily['equity'] = capital + daily.net_pnl.cumsum()
    return f, daily.reset_index()


def statistics(daily,capital=100000.):
    v = daily.net_pnl.to_numpy()
    eq = np.r_[capital, capital+np.cumsum(v)]
    rng = np.random.default_rng(17)
    if len(v):
        # Circular 7-operating-day bootstrap, retaining zero-trade days.
        starts = rng.integers(len(v), size=(2000, int(np.ceil(len(v)/7))))
        ix = (starts[:,:,None]+np.arange(7)) % len(v)
        totals = v[ix.reshape(2000,-1)[:,:len(v)]].sum(axis=1)
        lo, hi = np.quantile(totals,[.025,.975])
    else:
        lo = hi = 0.
    return dict(days=len(v), traded_days=int(daily.filled_mwh.gt(0).sum()),
        filled_mwh=float(daily.filled_mwh.sum()), net_pnl=float(v.sum()),
        worst_day=float(v.min()) if len(v) else 0.,
        max_drawdown=float((np.maximum.accumulate(eq)-eq).max()),
        net_excluding_best_day=float(v.sum()-max(v.max(),0)) if len(v) else 0.,
        bootstrap_low=float(lo), bootstrap_high=float(hi))


QUOTE_COLUMNS = ['security_id','exchange_code','delivery_date','forecast_at_utc',
    'quote_at_utc','received_at_utc','order_at_utc','bid','ask','bid_size_lots',
    'ask_size_lots','predicted_rt_peak','final_settlement','settlement_published_at_utc',
    'cash_settled_at_utc','margin_per_lot','roundtrip_fee_per_lot','source']


def validate_quotes(q):
    """Fail closed rather than use closing/settlement prices as entry quotes."""
    missing = set(QUOTE_COLUMNS)-set(q)
    if missing or q.empty:
        raise ValueError('Missing actual executable quotes: ' + ','.join(sorted(missing)))
    if q[QUOTE_COLUMNS].isna().any().any():
        raise ValueError('Null contract evidence')
    if not q.exchange_code.eq('ERA').all() or q.security_id.duplicated().any():
        raise ValueError('Require unique dated ERA contracts, not continuous futures')
    dates = pd.to_datetime(q.delivery_date)
    for col in ('forecast_at_utc','quote_at_utc','received_at_utc','order_at_utc','settlement_published_at_utc','cash_settled_at_utc'):
        q[col] = pd.to_datetime(q[col], utc=True)
    numeric = ['bid','ask','bid_size_lots','ask_size_lots','predicted_rt_peak','final_settlement','margin_per_lot','roundtrip_fee_per_lot']
    if not np.isfinite(q[numeric].to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite quote, prediction or account amount')
    if not ((q.forecast_at_utc <= q.order_at_utc) & (q.quote_at_utc <= q.received_at_utc)
            & (q.received_at_utc <= q.order_at_utc)
            & ((q.order_at_utc-q.quote_at_utc) <= pd.Timedelta(seconds=60))).all():
        raise ValueError('Late forecast, future information or stale quote')
    order_day = q.order_at_utc.dt.tz_convert('America/Chicago').dt.tz_localize(None).dt.normalize()
    if not dates.sub(order_day).eq(pd.Timedelta(days=1)).all():
        raise ValueError('Not a next-day contract entry')
    if not (q.settlement_published_at_utc > q.order_at_utc).all():
        raise ValueError('Settlement must be a later observation')
    if not (q.cash_settled_at_utc >= q.settlement_published_at_utc).all():
        raise ValueError('Cash cannot settle before final settlement publication')
    if not ((q.ask >= q.bid) & (q.ask_size_lots >= 1) & (q.bid_size_lots >= 0)
            & (q.margin_per_lot > 0) & (q.roundtrip_fee_per_lot >= 0)).all():
        raise ValueError('Crossed quote, insufficient size or missing margin/fee evidence')
    return q


def contract_replay(q, threshold=5., capital=100000.):
    """Long one dated ERA lot at displayed ask; requires quote persistence proof.

    This is a quote-conditional replay, not an assertion of a historical fill.
    Actual margin marks and broker limits must be independently supplied.
    """
    q = validate_quotes(q.copy()).sort_values('order_at_utc')
    equity = capital
    pending = None
    positions = []
    for _, r in q.iterrows():
        if pending is not None and pending[0] <= r.order_at_utc:
            equity += pending[1]
            pending = None
        edge = 16.*(r.predicted_rt_peak-r.ask)-r.roundtrip_fee_per_lot
        # Reserve margin and stress a -250 settlement; assumptions explicit.
        stress_loss = 16.*max(r.ask+250.,0.)+r.roundtrip_fee_per_lot
        lots = int(pending is None and edge > 16.*threshold and r.margin_per_lot <= equity*.2
                   and stress_loss <= equity*.02)
        pnl = lots*(16.*(r.final_settlement-r.ask)-r.roundtrip_fee_per_lot)
        reason = ('awaiting_cash_settlement' if pending is not None else
                  ('one_lot_quote_conditional' if lots else 'edge_or_risk_gate'))
        positions.append(dict(r, lots=lots,net_pnl=pnl,equity_before=equity,reason=reason))
        if lots:
            pending = (r.cash_settled_at_utc,pnl)
    result = pd.DataFrame(positions)
    return result


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    path = BASE/'code/reports/market_regimes_extended/model_inputs.parquet'
    f = pd.read_parquet(path).sort_values('delivery_start_utc').reset_index(drop=True)
    stamp_ok = pd.Series(True,index=f.index)
    for col in ('component_labels_available_at_utc','region_available_at_utc','load_labels_available_at_utc'):
        stamp_ok &= pd.to_datetime(f[col],utc=True).le(f.issue_at_utc)
    f.loc[~stamp_ok,['delivery_date','delivery_start_utc','issue_at_utc',
        'component_labels_available_at_utc']].to_csv(OUT/'excluded_uncertified_feature_rows.csv',index=False)
    f = f.loc[stamp_ok].reset_index(drop=True)
    audit_inputs(f)
    rt, da = archive_series(BASE/'output/rt15')
    f['rt_price_usd_mwh'] = rt.reindex(pd.DatetimeIndex(f.delivery_start_utc)).to_numpy()
    f['da_actual'] = da.reindex(pd.DatetimeIndex(f.delivery_start_utc)).to_numpy()
    # No realized load, tomorrow DA, gas observation or capacity proxy is admitted.
    x = pd.concat([physical_features(f,'RT'), market_features(f,rt,da), recent_shape(f,rt,da)], axis=1)
    x.to_parquet(OUT/'declared_features.parquet', index=False)
    ids = ['delivery_date','delivery_start_utc','issue_at_utc','hour_ending','rt_price_usd_mwh','da_actual']
    full = f[ids].copy()
    good = f.rt_price_usd_mwh.notna() & f.da_actual.notna()
    train = f.delivery_date.dt.year.eq(2023) & good
    val = f.delivery_date.dt.year.eq(2024) & good
    test = f.delivery_date.dt.year.ge(2025) & good
    predictions = []
    for target in ('rt', 'spread'):
        y = f.rt_price_usd_mwh - (f.da_actual if target == 'spread' else 0)
        for family in ('ridge','lightgbm'):
            model = (make_pipeline(SimpleImputer(add_indicator=True),StandardScaler(),Ridge(alpha=100.))
                if family == 'ridge' else LGBMRegressor(objective='regression', num_leaves=11,
                    n_estimators=200, learning_rate=.035,min_child_samples=100,reg_lambda=20,
                    verbosity=-1,n_jobs=1,random_state=17))
            model.fit(x.loc[train], y.loc[train])
            p = model.predict(x)
            joblib.dump(model, OUT/f'{family}_{target}_trained_2023.joblib')
            full[f'{family}_{target}'] = p
    # DA model shares the frozen train period, avoiding actual DA in the signal.
    dam = LGBMRegressor(objective='regression',num_leaves=11,n_estimators=200,
        learning_rate=.035,min_child_samples=100,reg_lambda=20,verbosity=-1,n_jobs=1,random_state=17)
    dam.fit(x.loc[train], f.loc[train,'da_actual'])
    full['predicted_da'] = dam.predict(x)
    joblib.dump(dam,OUT/'lightgbm_da_trained_2023.joblib')
    full['recent_spread'] = x.market_rt_hour_27d_median-x.market_da_hour_27d_median
    full['recent_rt'] = x.market_rt_hour_27d_median
    hourly = full.loc[val | test].copy()
    hourly = hourly.loc[hourly.hour_ending.between(7,22)].copy()
    counts = hourly.groupby('delivery_date').size()
    excluded = counts[counts.ne(16)].rename('available_peak_hours').reset_index()
    excluded.to_csv(OUT/'excluded_days.csv',index=False)
    hourly = hourly.loc[hourly.delivery_date.isin(counts[counts.eq(16)].index)].copy()
    summaries, chosen, risk_summaries = [], [], []
    for name in ('no_trade','always_buy','recent_spread','ridge','lightgbm','separate_rt_da',
                 'sell_recent','sell_ridge','sell_lightgbm'):
        h = hourly.copy()
        side = 'sell' if name.startswith('sell_') else 'buy'
        source = name.removeprefix('sell_')
        if source == 'recent': source = 'recent_spread'
        if source in ('ridge','lightgbm'):
            h['predicted_spread'], h['predicted_rt'] = h[source+'_spread'], h[source+'_rt']
        elif name == 'separate_rt_da':
            h['predicted_rt'] = h.lightgbm_rt
            h['predicted_spread'] = h.lightgbm_rt-h.predicted_da
        else:
            h['predicted_rt'] = h.recent_rt
            h['predicted_spread'] = {'no_trade':-1e9,'always_buy':1e9}.get(name,h.recent_spread)
        validation = h.loc[h.delivery_date.dt.year.eq(2024)]
        options = []
        for threshold in THRESHOLDS:
            _, d = auction_replay(validation,threshold,side=side)
            options.append((statistics(d)['net_pnl'],threshold))
        threshold = max(options,key=lambda z:(z[0],z[1]))[1]
        chosen.append(dict(model=name,threshold=threshold,validation_net=max(options)[0],selection='2024 net PnL at $1/MWh cost'))
        for year in (2024,2025,2026):
            cohort = h.loc[h.delivery_date.dt.year.eq(year)]
            if cohort.empty: continue
            for cost in (.5,1.,2.,5.):
                ledger, daily = auction_replay(cohort,threshold,cost,side=side)
                # Adverse one-day $5,000 RT scenario, not a universal price cap.
                stress = ledger.filled_mw*(5000.-ledger.da_actual)-ledger.fees_scenario
                worst_stress = stress.groupby(ledger.delivery_date).sum().min()
                summaries.append(dict(model=name,year=year,cost=cost,threshold=threshold,
                    worst_day_rt5000_scenario=float(min(worst_stress,0)),**statistics(daily)))
                if cost == 1.:
                    ledger.to_csv(OUT/f'{name}_{year}_orders.csv',index=False)
                    daily.to_csv(OUT/f'{name}_{year}_daily.csv',index=False)
            for capital in (100000.,250000.,1000000.,4100000.):
                guarded, daily = auction_replay(cohort,threshold,capital=capital,side=side,enforce_stress=True)
                risk_summaries.append(dict(model=name,year=year,capital=capital,
                    return_pct=100*daily.net_pnl.sum()/capital,**statistics(daily,capital)))
                if name=='sell_lightgbm' and year==2025:
                    guarded.to_csv(OUT/f'sell_lightgbm_2025_risk_{int(capital)}_orders.csv',index=False)
    hourly.to_csv(OUT/'hourly_forecasts.csv',index=False)
    metrics = pd.DataFrame(summaries)
    metrics.to_csv(OUT/'metrics.csv',index=False)
    pd.DataFrame(risk_summaries).to_csv(OUT/'risk_budget_metrics.csv',index=False)
    pd.DataFrame(columns=QUOTE_COLUMNS).to_csv(OUT/'ERA_actual_quote_template.csv',index=False)
    metadata = dict(status='Historical auction pilot; actual-contract backtest not established',
        training='2023',threshold_selection='2024',evaluation='2025; previously researched. 2026 excluded for missing component-source timestamps.',
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),features=x.columns.tolist(),
        thresholds=chosen, selected_buy_strategy=max(chosen[:6],key=lambda z:z['validation_net']), limitations=[
            'Final archive settlement history; original publication vintages not fully certified.',
            'Weather and physical forecast pipeline inherits original-vintage certification limits.',
            'Variable hourly auction bids with partial fills; not an exchange full-block futures fill.',
            'Sell-side follow-up was added after viewing the buy-side failure and is exploratory; same-sample profit cannot validate it.',
            'Short auction exposure can lose sharply during scarcity; a realized drawdown halt cannot prevent an intraday loss.',
            'Fees, risk floor, collateral, price impact and participation are not verified broker terms.',
            'No timestamped executable ERA quotes acquired; no actual-contract profitability claim.',
            'Years already used for forecast research; new chronological simulation is not a fresh untouched test.'])
    (OUT/'run.json').write_text(json.dumps(metadata,indent=2))
    selected = metrics.loc[metrics.cost.eq(1.)]
    rows = selected.to_html(index=False,float_format=lambda v:f'{v:,.2f}')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11,4))
    for name in ('ridge','lightgbm','separate_rt_da','sell_recent','sell_ridge','sell_lightgbm'):
        d = pd.read_csv(OUT/f'{name}_2025_daily.csv')
        ax.plot(pd.to_datetime(d.delivery_date),d.net_pnl.cumsum(),label=name)
    ax.axhline(0,color='black',lw=.6)
    ax.set(ylabel='Cumulative net dollars, 1MW',title='2025 auction replay: cost $1/MWh; short follow-ups exploratory')
    ax.legend(ncol=3,fontsize=8); fig.tight_layout();fig.savefig(OUT/'cumulative_pnl.png',dpi=150);plt.close(fig)
    import base64
    image = '<img style="max-width:100%" alt="Cumulative auction replay PnL" src="data:image/png;base64,'+base64.b64encode((OUT/'cumulative_pnl.png').read_bytes()).decode()+'">'
    limits = ''.join('<li>'+html.escape(s)+'</li>' for s in metadata['limitations'])
    (OUT/'TRADING_RESEARCH.html').write_text('<!doctype html><html><meta charset="utf-8"><title>ERCOT trading research</title><style>body{font:17px system-ui;max-width:1250px;margin:40px auto;color:#14243a;padding:20px}table{border-collapse:collapse;font-size:13px}td,th{padding:8px;border-bottom:1px solid #ddd}h1,h2{color:#124578}</style><h1>From price forecasts to a tradable signal</h1><p><b>Status: historical auction pilot. Actual-contract profitability is not established.</b></p><h2>What we tested</h2><p>At 9 a.m. Central, forecast tomorrow\'s prices. Submit 1 MW hourly buy bids for HE07–22 only when the forecast block RT-minus-DA spread clears the threshold. Each hour has its own limit, at most $50/MWh. Unfilled hours earn nothing. Cleared hours earn RT minus DA minus the cost scenario. This is a financial auction replay requiring an eligible market participant, not a retail brokerage order.</p><h2>Models and timing</h2><p>Train on 2023; choose thresholds on 2024. Freeze both for 2025 and available 2026. Compare no trade, always buy with the same bid limits, recent-hour median spread, ridge regression, direct LightGBM spread, and separately forecast RT minus DA. Inputs: calendar, forecast temperature/load/wind/solar/net load, admissible prior prices. The 15-minute model cannot be used the previous morning with future inputs.</p><h2>Results at $1/MWh assumed cost</h2>'+rows+'<h2>Risk and evidence limits</h2><ul>'+limits+'</ul><p>All capital results use a $100,000 illustrative account, 1MW maximum per hour and a 10% realized-equity drawdown halt. This is not an audited margin model. See metrics.csv for $0.50, $2 and $5/MWh scenarios and daily ledgers for concentration and losses.</p><h2>Actual contract action plan</h2><ol><li>Acquire dated ERA next-day bid/ask quotes, timestamps, displayed size and delivery dates; verify all timestamps against the signal.</li><li>Acquire official ERA final settlement and historical margin/fee terms. Reconcile to ERCOT HE07–22.</li><li>Buy at an available ask only if forecast settlement exceeds ask plus fees and a frozen risk buffer; one lot equals 16MWh. Do not use the prior settlement as an entry quote.</li><li>Replay quote persistence and latency, enforce cash, margin and loss limits, and stress quote spreads and scarce liquidity.</li><li>Freeze the rule before a new forward period. Report losses, uncertainty and dependence on the biggest winner.</li></ol><p>Public search: EIA 2023–2026 electricity workbooks checked: no ERCOT North rows. ICE product specification identifies ERA, but provides no historical executable quote tape. The quote template is an empty intake schema, never a results file.</p></html>')
    report = OUT/'TRADING_RESEARCH.html'
    content = report.read_text().replace('<h2>Risk and evidence limits</h2>',image+'<h2>Risk and evidence limits</h2>')
    content = content.replace('Freeze both for 2025 and available 2026.', 'Freeze both for 2025. Exclude 2026 physical rows because component-source availability timestamps are missing.')
    content = content.replace('<h2>Results at', '<p>Sell-side follow-ups reverse the signal and earn DA minus RT. They were added after viewing the buy-side failure: treat their results as exploratory. Scarcity prices can cause large short losses.</p><h2>Results at')
    highlight = ('<h2>Decision from this run</h2><p>The buy-side rule selected using 2024 lost $890.15 in 2025. '
        'A follow-up LightGBM sell rule earned $2,838.57 at $1/MWh assumed cost, or $554.57 at $5/MWh. '
        'Its worst observed day lost $625.84; removing its best winner leaves $2,049.58 at $1/MWh cost. '
        'The 95% block-bootstrap profit range is approximately −$380 to +$6,294. '
        '<b>This is a candidate, not demonstrated robust profitability.</b> The simpler recent-median sell rule '
        'earned more at $1 cost but lost money at $5 cost. Existing historical evaluation years and the sell-side follow-up '
        'cannot serve as a fresh independent validation. A one-day RT=$5,000 stress is shown in the results: '
        'the LightGBM sell rule can lose approximately $79,077 on a fully exposed day. '
        'That fails a 2% loss budget on the illustrative $100,000 account; an account around $4 million '
        'would be required for this particular stress alone at the tested 1MW size. '
        '<b>The tested short size is therefore unsuitable for that $100,000 risk budget.</b> '
        'A 10% drawdown halt cannot prevent that loss on already-cleared positions.</p>')
    content = content.replace('<h2>What we tested</h2>',highlight+'<h2>What we tested</h2>')
    guarded_table = pd.DataFrame(risk_summaries)
    guarded_table = guarded_table.loc[guarded_table.model.eq('sell_lightgbm') & guarded_table.year.eq(2025),
        ['capital','traded_days','net_pnl','return_pct','max_drawdown']]
    content = content.replace('<h2>Actual contract action plan</h2>',
        '<h2>Enforce the loss budget before ordering</h2><p>Reject the entire 1MW offered peak block if the '
        'submitted-limit stress exceeds 2% of starting capital. Use a $5/MWh fee cushion and hypothetical '
        'RT settlement at $5,000 for sells (−$250 for buys). This decision uses no future clearing price. '
        'These are scenarios, not guaranteed market bounds or historical margin requirements. '
        'The table shows how much capital a positive dollar PnL would need; it does not validate execution or capital efficiency.</p>'+
        guarded_table.to_html(index=False,float_format=lambda v:f'{v:,.3f}')+'<h2>Actual contract action plan</h2>')
    coverage_path = OUT/'raw/ice_swap_coverage.json'
    if coverage_path.exists():
        coverage = json.loads(coverage_path.read_text())
        n = sum(r['electricity_rows'] for r in coverage)
        masked = sum(r['masked_electricity_underliers'] for r in coverage)
        content = content.replace('</html>',
            '<h2>Public transaction-data search</h2><p>ICE Trade Vault samples from December 1, 2025 '
            f'and October 14, 2026 contain {n} electricity report rows, with {masked} masked underlying '
            'contract IDs. Texas-region rows include capacity, options and a monthly power swap; '
            'the samples cannot identify a next-day North Hub peak RT contract. These are reported '
            'transactions and amendments, not executable quotes. Earlier requested 2024/August 2025 '
            'files were rejected by the service retention window. This does not prove that no free '
            'suitable source exists; it establishes that these downloaded samples cannot support our '
            'contract backtest. A report’s dissemination timestamp, rather than an older execution '
            'timestamp, controls availability. See raw/ice_swap_coverage.json and public_swap_intake.py.</p>'
            '<p>Cash accounting: contract_replay now blocks new entries until the previous position’s '
            'cash settlement, not merely publication of its final price. Daily variation-margin marks '
            'are still required to verify actual collateral sufficiency. The auction risk halt uses '
            'completed results only from the assumed following-day 09:00 availability, never the '
            'eventual result of a day unfinished at the decision cutoff.</p></html>')
    report.write_text(content)
    print(selected[['model','year','threshold','traded_days','net_pnl','bootstrap_low','net_excluding_best_day']].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--validate-quotes',type=Path)
    args = parser.parse_args()
    if args.validate_quotes:
        validate_quotes(pd.read_csv(args.validate_quotes))
        print('Schema/timing checks passed. Execution and source verification still required.')
    else:
        run()
