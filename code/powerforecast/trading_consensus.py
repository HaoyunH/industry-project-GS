"""Three-model disagreement sizing on the retained historical auction replay."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
import joblib
import numpy as np
import pandas as pd

from .hourly_price_challengers import archive_series, physical_features, market_features, recent_shape
from .trading_strategy_inference import _load_xgboost
from .trading_sizing import BASE, POLICIES, block_history, prior_risk, desired_mw, size_replay, metrics

OUT = BASE / 'code/reports/model_orchestrations/consensus_sizing'
BUNDLES = BASE / 'code/reports/model_orchestrations/trading_strategies'
MODELS = ('random_forest', 'xgboost', 'recent_median')
START = '<!-- three-model-sizing:start -->'
END = '<!-- three-model-sizing:end -->'


def disagreement_multiplier(predictions, model):
    """Use the other two forecasts, never realized labels or the model's own vote."""
    if set(predictions.columns) != set(MODELS) or predictions.isna().any().any():
        raise ValueError('Expected complete, aligned forecasts from all three models')
    if not np.isfinite(predictions.to_numpy()).all():
        raise ValueError('Nonfinite forecast')
    return predictions.drop(columns=model).lt(0).sum(axis=1) / 2.


def build_orders():
    f = pd.read_parquet(BASE / 'code/reports/market_regimes_extended/model_inputs.parquet')
    f = f.sort_values('delivery_start_utc').reset_index(drop=True)
    good = np.ones(len(f), dtype=bool)
    for c in ('component_labels_available_at_utc', 'region_available_at_utc', 'load_labels_available_at_utc'):
        good &= pd.to_datetime(f[c], utc=True).le(f.issue_at_utc).to_numpy()
    f = f.loc[good & f.delivery_date.dt.year.isin([2024, 2025])].reset_index(drop=True)
    rt, da = archive_series(BASE / 'output/rt15')
    x = pd.concat([physical_features(f, 'RT'), market_features(f, rt, da), recent_shape(f, rt, da)], axis=1)
    for c in ('supply_buffer_gw', 'supply_buffer_fraction', 'buffer_below_5_gw'):
        x['planning_' + c] = f[c]
    f['rt_price_usd_mwh'] = rt.reindex(pd.DatetimeIndex(f.delivery_start_utc)).to_numpy()
    f['da_actual'] = da.reindex(pd.DatetimeIndex(f.delivery_start_utc)).to_numpy()
    manifest = json.loads((BUNDLES / 'contract.json').read_text())
    orders, audits = {}, []
    for name in MODELS:
        rule = manifest['strategies'][name]
        if name == 'recent_median':
            predicted_rt = x.market_rt_hour_27d_median.to_numpy()
            spread = predicted_rt - x.market_da_hour_27d_median.to_numpy()
        else:
            predictions = {}
            for target in ('rt', 'spread'):
                path = BUNDLES / rule['artifacts'][target]
                if hashlib.sha256(path.read_bytes()).hexdigest() != rule['sha256'][target]:
                    raise ValueError('Frozen model checksum mismatch')
                bundle = _load_xgboost(path) if name == 'xgboost' else joblib.load(path)
                predictions[target] = bundle['model'].predict(x[bundle['features']])
            predicted_rt, spread = predictions['rt'], predictions['spread']
        o = f[['delivery_date', 'delivery_start_utc', 'issue_at_utc', 'hour_ending',
               'rt_price_usd_mwh', 'da_actual']].copy()
        o['predicted_rt'], o['predicted_spread'] = predicted_rt, spread
        o = o.loc[o.hour_ending.between(7, 22)].groupby('delivery_date').filter(lambda g: len(g) == 16)
        mean = o.groupby('delivery_date').predicted_spread.transform('mean')
        o['order_mw'] = -(mean < -rule['threshold_usd_mwh'] - 1.).astype(float)
        o['limit_usd_mwh'] = np.maximum(o.predicted_rt + rule['threshold_usd_mwh'] + 1., -50.)
        o['filled_mw'] = o.order_mw * (o.da_actual > o.limit_usd_mwh)
        source_name = 'recent' if name == 'recent_median' else name
        saved = pd.read_csv(BUNDLES / f'evidence/sell_{source_name}_constant_1mw_orders.csv')
        saved['delivery_date'] = pd.to_datetime(saved.delivery_date)
        for c in ('delivery_start_utc', 'issue_at_utc'):
            saved[c] = pd.to_datetime(saved[c], utc=True)
        a = o.loc[o.delivery_date.dt.year.eq(2025)].set_index('delivery_start_utc')
        b = saved.set_index('delivery_start_utc')
        if not a.index.equals(b.index):
            raise ValueError('Mismatched saved evaluation dates')
        for c in ('order_mw', 'filled_mw'):
            np.testing.assert_array_equal(a[c], b[c])
        np.testing.assert_allclose(a.predicted_spread, b.predicted_spread, atol=3e-5, rtol=0)
        audits.append(dict(model=name, maximum_spread_difference=float(abs(a.predicted_spread-b.predicted_spread).max()),
                           orders_identical=True, fills_identical=True))
        # Preserve the original float precision and auction labels for evaluation.
        orders[name] = pd.concat([o.loc[o.delivery_date.dt.year.eq(2024)], saved[o.columns]], ignore_index=True)
    return orders, audits


def matching_constant(replay, target_mwh):
    """Ex-post exposure diagnostic only; never a deployable sizing calibration."""
    low, high = 0, 300
    while high-low > 1:
        mid = (low+high)//2
        if replay(mid/100).filled_mwh.sum() < target_mwh:
            low = mid
        else:
            high = mid
    candidates = [(q/100, replay(q/100)) for q in (low, high)]
    return min(candidates, key=lambda z: (abs(z[1].filled_mwh.sum()-target_mwh), z[0]))


def run():
    orders, audits = build_orders()
    signals = pd.DataFrame({n: o.groupby('delivery_date').predicted_spread.mean() for n, o in orders.items()})
    history = block_history()
    cache, calibration = {}, []
    for day in history.loc[history.delivery_date.dt.year.eq(2024), 'delivery_date']:
        issue = (day-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
        risk = prior_risk(history, issue, 'sell')
        if risk:
            calibration.append(risk['volatility'])
    ref = max(float(np.median(calibration)), 25.)
    for _, g in orders['random_forest'].groupby('delivery_date'):
        issue = pd.Timestamp(g.issue_at_utc.iloc[0])
        cache[(issue, 'sell')] = prior_risk(history, issue, 'sell')
    rows, ledgers = [], []
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ('random_forest', 'xgboost'):
        o = orders[name]
        validation = o.loc[o.delivery_date.dt.year.eq(2024)]
        evaluation = o.loc[o.delivery_date.dt.year.eq(2025)]
        multiplier = disagreement_multiplier(signals, name)
        for policy in POLICIES:
            schedules = []
            for day, g in o.groupby('delivery_date'):
                issue = pd.Timestamp(g.issue_at_utc.iloc[0])
                risk = cache[(issue, 'sell')]
                edge = -g.predicted_spread.mean()*16.-16.
                q = desired_mw(policy, risk, edge, ref, 5e6) if risk else 0.
                # Clock fields validate sizing; original-vintage limitations remain.
                schedules.append(dict(delivery_date=day, requested_mw=q*multiplier.loc[day],
                    sizing_issue_at_utc=issue, training_labels_latest_available_at_utc=issue,
                    state_available_at_utc=issue))
            schedule = pd.DataFrame(schedules)

            def replay(frame, constant=None, cost=1., use_consensus=True):
                s = schedule.loc[schedule.delivery_date.isin(frame.delivery_date)].copy()
                if constant is not None:
                    s['requested_mw'] = constant
                return size_replay(frame, history, policy, 'sell', 0., ref, cost=cost,
                    risk_cache=cache, sizing_schedule=s if use_consensus else None)[1]

            original = replay(evaluation, use_consensus=False)
            changed = replay(evaluation)
            validation_daily = replay(validation)
            active = validation.groupby('delivery_date').order_mw.apply(lambda z: z.ne(0).any())
            q = float(validation_daily.loc[validation_daily.delivery_date.isin(active[active].index), 'submitted_mw'].mean())
            if not np.isfinite(q):
                q = 0.
            calibrated = replay(evaluation, constant=q)
            matched_q, matched = matching_constant(lambda quantity: replay(evaluation, constant=quantity),
                                                   changed.filled_mwh.sum())
            expensive = replay(evaluation, cost=5.)
            row = dict(model=name, policy=policy, constant_mw_from_2024=q, ex_post_matched_mw=matched_q)
            for label, d in [('original', original), ('consensus', changed), ('calibrated_constant', calibrated),
                             ('matched_constant', matched), ('consensus_cost5', expensive)]:
                row.update({label+'_'+k: v for k, v in metrics(d).items()})
                ledgers.append(d.assign(model=name, base_policy=policy, comparison=label))
            rows.append(row)
            print(name, policy, round(row['consensus_net_pnl'], 2), round(row['consensus_max_drawdown'], 2), flush=True)
    results = pd.DataFrame(rows)
    results.to_csv(OUT / 'comparison.csv', index=False)
    pd.concat(ledgers, ignore_index=True).to_csv(OUT / 'daily_ledgers.csv', index=False)
    signals.to_csv(OUT / 'agreement_daily.csv', index_label='delivery_date')
    (OUT / 'run.json').write_text(json.dumps(dict(
        models=MODELS, rule='Other-model negative mean RT-minus-DA votes / 2; zero is not a sell vote.',
        forecast_train_year=2023, calibration_year=2024, evaluation_year=2025,
        reference_volatility=ref, capital=5000000, granularity_mw=.01, cost=1,
        parity=audits, limitations=[
            'Previously researched evaluation dates; neither this rule nor its model choice was prospectively frozen.',
            'Historical own-generation forecasts are retained research inputs, not certified ERCOT forecast vintages.',
            '2024 matching uses original strategy-active days, not future 2025 fills.',
            '2025 matched quantity is an ex-post diagnostic, not an implementable rule.',
            'Common synthetic account, partial hourly fills and cost assumptions are unchanged.'
        ]), indent=2)+'\n', encoding='utf-8')
    update_reports()


def report_html():
    path = OUT / 'comparison.csv'
    if not path.exists():
        return ''
    r = pd.read_csv(path)
    labels = {'constant_1mw': 'Constant 1MW requested', 'inverse_volatility': 'Inverse volatility',
              'inverse_variance': 'Inverse variance', 'edge_over_variance': 'Edge / variance',
              'empirical_tail_budget': 'Empirical tail budget', 'fractional_kelly_approx': 'Fractional Kelly approximation'}
    tables = []
    for name, title in [('random_forest', 'Random Forest'), ('xgboost', 'XGBoost')]:
        z = r.loc[r.model.eq(name)].copy()
        table = pd.DataFrame({'Sizing rule': z.policy.map(labels),
            'Original net $': z.original_net_pnl, 'Original drawdown $': z.original_max_drawdown,
            'Consensus net $': z.consensus_net_pnl, 'Consensus drawdown $': z.consensus_max_drawdown,
            'Matched fixed net $': z.matched_constant_net_pnl, 'Matched fixed drawdown $': z.matched_constant_max_drawdown})
        tables.append('<h4>'+title+'</h4><div class="table-wrap scroll">'+table.to_html(index=False, float_format=lambda x: f'{x:,.2f}')+'</div>')
    x = r.loc[r.model.eq('xgboost') & r.policy.eq('inverse_variance')].iloc[0]
    rf = r.loc[r.model.eq('random_forest') & r.policy.eq('constant_1mw')].iloc[0]
    return START+'\n<h3>Three-model disagreement sizing</h3>'+(
        '<p>RF, XGBoost and the recent same-hour median vote using their predicted peak-average RT-minus-DA direction. '
        'For each strategy, both other forecasts below zero retain its requested MW; one retains half; neither means no order. '
        'Original triggers and hourly limits stay fixed. The multiplier is applied before the existing account caps, cash lock and rounding.</p>'
        '<details><summary>Earlier sizing rules — supporting comparisons</summary>'
        '<p>Same 333 complete 2025 peak days, $5m research account and $1/MWh assumed cost. '
        'These are additional historical research variants, not replacements for the original results.</p>')+''.join(tables)+(
        f'<p><b>XGBoost inverse-variance example:</b> net profit ${x.consensus_net_pnl:,.2f}, maximum drawdown '
        f'${x.consensus_max_drawdown:,.2f}, filled exposure {x.consensus_filled_mwh:,.2f} MWh. '
        f'The ex-post matched fixed request ({x.ex_post_matched_mw:.2f} MW) earns ${x.matched_constant_net_pnl:,.2f} '
        f'with ${x.matched_constant_max_drawdown:,.2f} drawdown on {x.matched_constant_filled_mwh:,.2f} MWh. '
        f'The fixed request calibrated in 2024 earns ${x.calibrated_constant_net_pnl:,.2f} '
        f'with ${x.calibrated_constant_max_drawdown:,.2f} drawdown. At $5/MWh cost, consensus net profit is '
        f'${x.consensus_cost5_net_pnl:,.2f}.</p>'
        f'<p>RF simple disagreement sizing earns ${rf.consensus_net_pnl:,.2f} versus ${rf.original_net_pnl:,.2f} originally; '
        'its improvement is not clear. Benefits are model-dependent. Full-block model agreement is not a calibrated probability of profit.</p>'
        '<p>The matched-fixed columns choose a constant request after observing 2025 filled MWh and are diagnostic only; '
        '0.01 MW rounding prevents exact matching. A separate constant uses 2024 average submitted quantity and is frozen for 2025. '
        'The same dates have been examined repeatedly; neither the reference-model choice nor these new sizing comparisons is an untouched test. '
        'Historical physical inputs remain research forecasts, not certified ERCOT STWPF/STPPF vintages. '
        'Source results: <code>code/reports/model_orchestrations/consensus_sizing/comparison.csv</code>.</p>\n')+'</details>'+stochastic_report_html()+END


def stochastic_report_html():
    path = OUT / 'stochastic_metrics.csv'
    if not path.exists():
        return ''
    r = pd.read_csv(path)
    policies = {
        'gaussian_ou_volatility': 'gaussian_ou_volatility',
        'jump_ou_volatility': 'jump_ou_volatility',
        'jump_tail_budget': 'jump_tail_budget',
        'jump_probability_gate': 'jump_probability_gate',
        'residual_jump_tail': 'residual_jump_tail',
        'residual_jump_probability_gate': 'residual_jump_probability_gate'}
    names = {'constant_1mw': 'Constant 1MW requested', 'original': 'Without consensus',
             'consensus': 'With consensus', 'matched_constant': '2024-calibrated constant',
             'ex_post_matched_constant': 'Ex-post exposure-matched constant'}

    def table(z):
        t = pd.DataFrame({'Sizing rule': z.policy.map(policies), 'Comparison': z.comparison.map(names),
            'Net profit USD': z.net_pnl, 'Maximum drawdown USD': z.max_drawdown,
            'Worst day USD': z.worst_day, 'Filled MWh': z.filled_mwh,
            'Daily hit ratio': z.daily_hit_ratio.map(lambda x: f'{100*x:.1f}%' if pd.notna(x) else 'N/A'),
            'Filled-hour hit ratio': z.filled_hour_hit_ratio.map(lambda x: f'{100*x:.1f}%' if pd.notna(x) else 'N/A')})
        return '<div class="table-wrap scroll">'+t.to_html(index=False, float_format=lambda x: f'{x:,.2f}')+'</div>'

    body = ('<h3>Consensus applied to the original stochastic sizing rules</h3>'
        '<p>These are the same Gaussian OU, OU-jump and forecast-error rules described earlier, with the same '
        'saved parameters, 12,000 simulated paths, random seeds, tail budget, probability gates and shared account constraints. '
        'Each original result is checked against the retained report metrics before adding consensus. '
        'The only change is multiplying requested MW by 1, 0.5 or 0 before the account caps.</p>'
        '<p>Evaluation names and denominators match the earlier sections: net profit and maximum drawdown in USD, '
        'worst daily net profit, filled MWh, profitable filled days / filled trading days, and profitable filled hours / filled hours. '
        'No-fill observations are excluded from hit ratios. Filled break-even observations remain in the denominator.</p>')
    for model, title in [('sell_random_forest', 'Random Forest'), ('sell_xgboost', 'XGBoost')]:
        z = r.loc[r.model.eq(model) & r.cost.eq(1)].copy()
        primary = z.loc[z.comparison.isin(['original', 'consensus'])]
        baseline = z.loc[z.comparison.eq('constant_1mw')].head(1).copy()
        baseline['policy'] = 'constant_1mw'
        policies['constant_1mw'] = 'Constant 1MW requested'
        body += '<h4>'+title+' — $1/MWh cost</h4>'+table(pd.concat([baseline, primary]))
        controls = z.loc[z.comparison.isin(['consensus', 'matched_constant', 'ex_post_matched_constant'])]
        body += '<details><summary>'+title+' — fixed-quantity controls</summary>'+table(controls)+'</details>'
        high = r.loc[r.model.eq(model) & r.cost.eq(5) & r.comparison.isin(['original', 'consensus', 'ex_post_matched_constant'])]
        body += '<details><summary>'+title+' — $5/MWh cost sensitivity</summary>'+table(high)+'</details>'
    body += ('<p><b>Control quantities:</b> the 2024-calibrated constant uses average permitted submitted MW '
        'on original strategy-active 2024 days after applying consensus, then stays fixed for 2025. '
        'It matches calibration exposure, not necessarily 2025 fills. The ex-post exposure-matched constant is chosen '
        'on the 0.01MW grid to approximate 2025 consensus filled MWh at $1/MWh cost; its request is then unchanged '
        'in the $5 sensitivity. This second comparison is diagnostic, not an advance trading rule.</p>'
        '<p>Forecast-error rules use all of 2024 to fit the risk distribution. They therefore have no '
        '2024-calibrated quantity control here: using that same fit to calculate 2024 positions would introduce future information. '
        'Their controls are constant 1MW requested, the unchanged forecast-error rule and the ex-post exposure match.</p>')
    for model, title in [('sell_random_forest', 'Random Forest'), ('sell_xgboost', 'XGBoost')]:
        z = r.loc[r.model.eq(model) & r.policy.eq('residual_jump_tail') & r.cost.eq(1)].set_index('comparison')
        original, changed, matched = [z.loc[k] for k in ('original', 'consensus', 'ex_post_matched_constant')]
        body += (f'<p><b>{title}, forecast-error jump-tail:</b> without consensus, net profit '
            f'${original.net_pnl:,.2f} and drawdown ${original.max_drawdown:,.2f}; with consensus, '
            f'${changed.net_pnl:,.2f} and ${changed.max_drawdown:,.2f}. The ex-post matched constant earns '
            f'${matched.net_pnl:,.2f} with ${matched.max_drawdown:,.2f} drawdown. '
            'Read profit, drawdown and exposure together; agreement is not a calibrated win probability.</p>')
    body += ('<p><b>Interpretation:</b> for both models, all four market-spread OU/jump consensus variants '
        'earn less and have larger drawdowns than their ex-post exposure-matched constants. '
        'The forecast-error variants are more competitive: RF forecast-error jump-tail shows a modest '
        'profit/drawdown advantage over its matched constant, while XGBoost mainly exchanges some profit '
        'for a substantially smaller drawdown. These results do not justify replacing every sizing rule with consensus.</p>')
    return body+('<p>These remain exploratory comparisons on previously studied dates. '
        'The stochastic distribution still represents the full block, not the joint pattern of hourly auction fills. '
        'Consensus does not repair the probability-calibration limitation discussed above. '
        'Detailed metrics, schedules and daily ledgers are retained under '
        '<code>code/reports/model_orchestrations/consensus_sizing/</code>. '
        'Reproduce with <code>python -m powerforecast.trading_consensus_stochastic</code> '
        'using the project environment and <code>PYTHONPATH=code</code>.</p>')


def insert_report_section(document):
    section = report_html()
    if not section:
        return document
    if START in document:
        return re.sub(re.escape(START)+r'.*?'+re.escape(END), lambda _: section, document, flags=re.S)
    anchors = ('<h2>13. What could actually be implemented next</h2>',
               '<h2>6. Better sizing needs more than a smoother formula</h2>')
    for anchor in anchors:
        if anchor in document:
            return document.replace(anchor, section+'\n'+anchor, 1)
    raise ValueError('Report insertion anchor missing')


def update_reports():
    for directory in (BASE / 'code/reports/final_project', BASE / 'week 6 pre'):
        for name in ('FINAL_PROJECT_REPORT.html', 'MATHEMATICAL_SIZING_REPORT.html'):
            path = directory / name
            if path.exists():
                path.write_text(insert_report_section(path.read_text(encoding='utf-8')), encoding='utf-8')
    manifest = BASE / 'code/reports/final_project/artifact_manifest.json'
    if manifest.exists():
        records = json.loads(manifest.read_text())
        for row in records:
            path = BASE / row['path']
            if path.parent == manifest.parent and path.suffix == '.html':
                row.update(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        manifest.write_text(json.dumps(records, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports-only', action='store_true')
    args = parser.parse_args()
    update_reports() if args.reports_only else run()
