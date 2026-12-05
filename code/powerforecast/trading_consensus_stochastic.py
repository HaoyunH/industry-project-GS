"""Apply the unchanged three-model multiplier to retained stochastic sizing rules."""
import hashlib
import json

import numpy as np
import pandas as pd

from .trading_consensus import OUT, BUNDLES, build_orders, disagreement_multiplier, matching_constant, update_reports
from .trading_sizing import BASE, block_history, prior_risk, size_replay, metrics
from .trading_jump_sizing import seasonal_value, simulate_transition, ou_moments, make_schedule, hit_statistics

MARKET_POLICIES = ('gaussian_ou_volatility', 'jump_ou_volatility',
                   'jump_tail_budget', 'jump_probability_gate')
ERROR_POLICIES = ('residual_jump_tail', 'residual_jump_probability_gate')


def apply_consensus(schedule, multiplier):
    s = schedule.copy()
    days = pd.to_datetime(s.delivery_date)
    votes = multiplier.reindex(days)
    if votes.isna().any() or not votes.isin([0., .5, 1.]).all():
        raise ValueError('Missing or invalid cutoff-time consensus multiplier')
    s['consensus_multiplier'] = votes.to_numpy()
    s['requested_mw'] *= s.consensus_multiplier
    return s


def market_library(history, dates, fits):
    """Replay saved monthly fits; do not refit or overwrite original experiments."""
    library = {}
    for day in sorted(pd.to_datetime(dates).unique()):
        day = pd.Timestamp(day)
        issue = (day-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
        key = issue.tz_convert('America/Chicago').strftime('%Y-%m')
        fit = fits[key]
        trained = pd.Timestamp(fit['training_labels_latest_available_at_utc'])
        if trained > issue:
            raise ValueError('Monthly risk fit used future labels')
        known = history.loc[history.available_at_utc.le(issue)].sort_values('delivery_date')
        last = known.iloc[-1]
        horizon = float((day-pd.Timestamp(last.delivery_date)).days)
        if horizon < 1:
            raise ValueError('Future risk state')
        state = float(last.dart-seasonal_value(fit, [last.delivery_date])[0])
        entry = dict(sizing_issue_at_utc=issue, training_labels_latest_available_at_utc=trained,
                     state_available_at_utc=last.available_at_utc, fit_month=key,
                     jump_converged=fit['jump']['converged'])
        for kind in ('gaussian', 'jump'):
            p = fit[kind]
            moments = ou_moments(p, horizon)
            draw = simulate_transition(p, state, horizon,
                                       np.random.default_rng(int(day.strftime('%Y%m%d'))+17))
            entry[kind+'_centered_noise'] = draw-(moments['rho']*state+moments['jump_mean'])
            entry[kind+'_volatility_block'] = 16*np.sqrt(moments['brownian_variance']+moments['jump_variance'])
        library[day] = entry
    return library


def error_schedules(orders, fitted):
    """Original 2024 error fit, frozen parameters, past-only error-state updates."""
    errors = orders.groupby('delivery_date').agg(
        prediction=('predicted_spread', lambda z: -z.mean()),
        actual=('da_actual', 'mean'), rt=('rt_price_usd_mwh', 'mean')).reset_index()
    errors['dart'] = errors.actual-errors.rt-errors.prediction
    errors['available_at_utc'] = pd.DatetimeIndex(
        errors.delivery_date+pd.Timedelta(days=1, hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
    rows = []
    for day, g in orders.loc[orders.delivery_date.dt.year.eq(2025)].groupby('delivery_date'):
        issue = pd.Timestamp(g.issue_at_utc.iloc[0])
        trained = pd.Timestamp(fitted['training_labels_latest_available_at_utc'])
        if trained > issue:
            raise ValueError('Forecast-error fit used future labels')
        last = errors.loc[errors.available_at_utc.le(issue)].iloc[-1]
        horizon = float((day-last.delivery_date).days)
        if horizon < 1:
            raise ValueError('Future forecast error')
        state = float(last.dart-seasonal_value(fitted, [last.delivery_date])[0])
        draw = seasonal_value(fitted, [day])[0]+simulate_transition(
            fitted['jump'], state, horizon, np.random.default_rng(int(day.strftime('%Y%m%d'))+17))
        payoff = 16*(-float(g.predicted_spread.mean())+draw-1.)
        loss = -payoff
        es = max(float(loss[loss >= np.quantile(loss, .95)].mean()), 100.)
        probability, mean = float((payoff > 0).mean()), float(payoff.mean())
        q = float(np.clip(500./es, 0., 3.)) if fitted['jump']['converged'] else 0.
        for policy in ERROR_POLICIES:
            requested = q if policy == 'residual_jump_tail' or (probability >= .6 and mean > 0) else 0.
            rows.append(dict(delivery_date=day, policy=policy, requested_mw=requested,
                sizing_issue_at_utc=issue, training_labels_latest_available_at_utc=trained,
                state_available_at_utc=last.available_at_utc, estimated_es95=es,
                probability_fullblock_profit=probability, conditional_expected_fullblock_pnl=mean))
    result = pd.DataFrame(rows)
    return {p: result.loc[result.policy.eq(p)].copy() for p in ERROR_POLICIES}


def verify_original(model, policy, cost, observed):
    filename = '147_mathematical_sizing_metrics.csv' if policy in MARKET_POLICIES else '149_residual_sizing_metrics.csv'
    expected = pd.read_csv(BASE / 'code/reports/final_project/evidence' / filename)
    expected = expected.loc[expected.model.eq('sell_'+model) & expected.policy.eq(policy) & expected.cost.eq(cost)]
    if 'granularity_mw' in expected:
        expected = expected.loc[expected.granularity_mw.eq(.01)]
    if len(expected) != 1:
        raise ValueError('Missing unique original stochastic comparison')
    for col in ('net_pnl', 'max_drawdown', 'worst_day', 'filled_mwh'):
        np.testing.assert_allclose(observed[col], expected.iloc[0][col], atol=1e-5, rtol=1e-9,
                                   err_msg=f'{model} {policy} {cost}: original {col} mismatch')


def run():
    orders, parity = build_orders()
    signals = pd.DataFrame({n: o.groupby('delivery_date').predicted_spread.mean() for n, o in orders.items()})
    history = block_history()
    history['dart'] = -history.rt_minus_da_block/16.
    fits_path = BUNDLES / 'evidence/fitted_parameters.json'
    error_path = BUNDLES / 'evidence/residual_parameters.json'
    fits = json.loads(fits_path.read_text())
    error_fits = json.loads(error_path.read_text())
    library = market_library(history, signals.index, fits)
    cache = {(entry['sizing_issue_at_utc'], 'sell'): prior_risk(history, entry['sizing_issue_at_utc'], 'sell')
             for entry in library.values()}
    ref = json.loads((OUT / 'run.json').read_text())['reference_volatility']
    results, ledgers, schedules = [], [], []
    for model in ('random_forest', 'xgboost'):
        o = orders[model]
        val, evaluation = [o.loc[o.delivery_date.dt.year.eq(y)] for y in (2024, 2025)]
        multiplier = disagreement_multiplier(signals, model)
        errors = error_schedules(o, error_fits['sell_'+model])
        for policy in MARKET_POLICIES+ERROR_POLICIES:
            original = make_schedule(o, library, policy, ref) if policy in MARKET_POLICIES else errors[policy]
            consensus = apply_consensus(original, multiplier)
            schedules.extend([original.assign(model=model, sizing_rule=policy, comparison='original'),
                              consensus.assign(model=model, sizing_rule=policy, comparison='consensus')])

            def replay(frame, schedule=None, quantity=None, cost=1.):
                s = schedule
                if quantity is not None:
                    s = original.loc[original.delivery_date.isin(frame.delivery_date)].copy()
                    s['requested_mw'] = quantity
                return size_replay(frame, history, policy, 'sell', 0., ref, cost=cost,
                                   risk_cache=cache, sizing_schedule=s)

            calibration_q = None
            if policy in MARKET_POLICIES:
                _, v = replay(val, consensus.loc[consensus.delivery_date.dt.year.eq(2024)])
                active = val.groupby('delivery_date').order_mw.apply(lambda z: z.ne(0).any())
                calibration_q = float(v.loc[v.delivery_date.isin(active[active].index), 'submitted_mw'].mean())
                if not np.isfinite(calibration_q):
                    calibration_q = 0.
            changed_schedule = consensus.loc[consensus.delivery_date.dt.year.eq(2025)]
            original_schedule = original.loc[original.delivery_date.dt.year.eq(2025)]
            _, changed = replay(evaluation, changed_schedule)
            q, _ = matching_constant(lambda quantity: replay(evaluation, quantity=quantity)[1],
                                     changed.filled_mwh.sum())
            for cost in (1., 5.):
                cases = [('constant_1mw', None, 1.), ('original', original_schedule, None),
                         ('consensus', changed_schedule, None), ('ex_post_matched_constant', None, q)]
                if calibration_q is not None:
                    cases.append(('matched_constant', None, calibration_q))
                for comparison, s, quantity in cases:
                    hourly, daily = replay(evaluation, s, quantity, cost)
                    values = {**metrics(daily), **hit_statistics(daily, hourly)}
                    if comparison == 'original':
                        verify_original(model, policy, cost, values)
                    results.append(dict(model='sell_'+model, policy=policy, comparison=comparison,
                        cost=cost, granularity_mw=.01, capital=5e6,
                        constant_mw=quantity, calibration_year=2024 if comparison == 'matched_constant' else np.nan,
                        **values))
                    ledgers.append(daily.assign(model='sell_'+model, base_policy=policy,
                                               comparison=comparison, cost=cost))
            print(model, policy, 'original parity passed; consensus replay complete', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(OUT / 'stochastic_metrics.csv', index=False)
    pd.concat(ledgers, ignore_index=True).to_csv(OUT / 'stochastic_daily_ledgers.csv', index=False)
    pd.concat(schedules, ignore_index=True).to_csv(OUT / 'stochastic_schedules.csv', index=False)
    (OUT / 'stochastic_run.json').write_text(json.dumps(dict(
        policies=MARKET_POLICIES+ERROR_POLICIES, models=['sell_random_forest', 'sell_xgboost'],
        source_parameter_sha256={str(p.relative_to(BASE)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in (fits_path, error_path)},
        price_forecast_parity=parity, original_metric_parity='All rules, both costs, four metrics checked.',
        simulation='Original 12000 paths, daily seed YYYYMMDD+17; saved fits, no refitting.',
        controls={'constant_1mw': 'Same constant-1MW-requested baseline as earlier sections.',
                  'original': 'Identical stochastic sizing without consensus.',
                  'matched_constant': '2024-calibrated constant using consensus active-day submitted MW; market-risk rules only.',
                  'ex_post_matched_constant': 'Closest 0.01MW constant to 2025 consensus filled MWh at cost 1; diagnostic, frozen for cost 5.'},
        limitations=['Forecast-error fit uses all 2024; no in-sample 2024 sizing calibration is allowed.',
                     'Full-block risk does not jointly model hourly auction fills.',
                     'Previously researched 2025 dates; not untouched performance evidence.',
                     'Historical physical forecast and synthetic-account limitations remain unchanged.']), indent=2)+'\n', encoding='utf-8')
    update_reports()


if __name__ == '__main__':
    run()
