"""Use 2024 out-of-training forecast errors, not in-sample residuals, for sizing."""
import json
import numpy as np
import pandas as pd
from .trading_jump_sizing import OUT,MODELS,fit_models,seasonal_value,simulate_transition,paths_for,hit_statistics
from .trading_sizing import OUT as PREVIOUS,size_replay,metrics,prior_risk


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    history=pd.read_csv(PREVIOUS/'market_risk_history.csv')
    history.delivery_date=pd.to_datetime(history.delivery_date)
    history.available_at_utc=pd.to_datetime(history.available_at_utc,utc=True)
    ref=json.loads((PREVIOUS/'sizing_rules.json').read_text())['reference_vol_2024_median']
    results=[];parameters={};calibrations=[]
    for model in MODELS:
        parts=[]
        for year in [2024,2025]:
            part=pd.read_csv(paths_for(model,year))
            # These forecasts were fitted on 2023 only; 2024 errors are OOF
            # relative to the forecast estimator, despite prior model selection.
            part['forecast_dart']=-part.predicted_spread
            part['actual_dart']=part.da_actual-part.rt_price_usd_mwh
            d=part.groupby('delivery_date').agg(prediction=('forecast_dart','mean'),actual=('actual_dart','mean'))
            d['dart']=d.actual-d.prediction
            d=d.reset_index();d.delivery_date=pd.to_datetime(d.delivery_date)
            d['available_at_utc']=pd.DatetimeIndex(d.delivery_date+pd.Timedelta(days=1,hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
            parts.append(d)
        errors=pd.concat(parts).sort_values('delivery_date')
        training=errors.loc[errors.delivery_date.dt.year.eq(2024)]
        fitted=fit_models(training)
        parameters[model]=fitted
        evaluation=pd.read_csv(paths_for(model,2025))
        schedules=[]
        calibration=[]
        for day,g in evaluation.groupby('delivery_date',sort=True):
            day=pd.Timestamp(day);issue=pd.Timestamp(g.issue_at_utc.iloc[0])
            if pd.Timestamp(fitted['training_labels_latest_available_at_utc'])>issue:
                raise ValueError('Residual model trained after order')
            known=errors.loc[errors.available_at_utc.le(issue)]
            last=known.iloc[-1];h=float((day-last.delivery_date).days)
            if h<1:raise ValueError('Future residual observed')
            state=float(last.dart-seasonal_value(fitted,[last.delivery_date])[0])
            draw=seasonal_value(fitted,[day])[0]+simulate_transition(fitted['jump'],state,h,
                np.random.default_rng(int(day.strftime('%Y%m%d'))+17))
            forecast=-float(g.predicted_spread.mean())
            payoff=16*(forecast+draw-1.)
            loss=-payoff;es=max(float(loss[loss>=np.quantile(loss,.95)].mean()),100.)
            probability=float((payoff>0).mean());mean=float(payoff.mean())
            q=float(np.clip(500./es,0.,3.)) if fitted['jump']['converged'] else 0.
            for policy in ['residual_jump_tail','residual_jump_probability_gate']:
                requested=q if policy=='residual_jump_tail' or (probability>=.6 and mean>0) else 0.
                schedules.append(dict(delivery_date=day,policy=policy,requested_mw=requested,
                    sizing_issue_at_utc=issue,
                    training_labels_latest_available_at_utc=pd.Timestamp(fitted['training_labels_latest_available_at_utc']),
                    state_available_at_utc=last.available_at_utc,probability_fullblock_profit=probability,
                    conditional_expected_fullblock_pnl=mean,estimated_es95=es))
            actual=errors.loc[errors.delivery_date.eq(day),'actual'].iloc[0]
            low,high=np.quantile(forecast+draw,[.05,.95])
            calibration.append(dict(delivery_date=day,predicted_fullblock_win_probability=probability,
                actual_fullblock_win=bool(actual>1.),predicted_dart_low90=low,predicted_dart_high90=high,
                actual_dart=actual,covered90=bool(low<=actual<=high),brier=(probability-float(actual>1.))**2))
        pd.DataFrame(calibration).to_csv(OUT/f'{model}_residual_risk_calibration.csv',index=False)
        calibrations.append(dict(model=model,coverage90=float(pd.DataFrame(calibration).covered90.mean()),
            mean_brier=float(pd.DataFrame(calibration).brier.mean()),
            constant_win_probability_from_2024=float(training.actual.gt(1.).mean()),
            constant_probability_brier=float(np.mean((float(training.actual.gt(1.).mean())-
                pd.DataFrame(calibration).actual_fullblock_win.astype(float))**2)),
            evaluation_days=len(calibration)))
        schedules=pd.DataFrame(schedules)
        schedules.to_csv(OUT/f'{model}_residual_sizing_schedule.csv',index=False)
        cache={(pd.Timestamp(g.issue_at_utc.iloc[0]),'sell'):prior_risk(history,pd.Timestamp(g.issue_at_utc.iloc[0]),'sell')
               for _,g in evaluation.groupby('delivery_date')}
        for policy in ['residual_jump_tail','residual_jump_probability_gate']:
            for cost in [1.,5.]:
                orders,daily=size_replay(evaluation,history,policy,'sell',0.,ref,cost=cost,risk_cache=cache,
                    sizing_schedule=schedules.loc[schedules.policy.eq(policy)])
                results.append(dict(model=model,policy=policy,cost=cost,
                    **{**metrics(daily),**hit_statistics(daily,orders)}))
                if cost==1.:
                    orders.to_csv(OUT/f'{model}_{policy}_orders.csv',index=False)
                    daily.to_csv(OUT/f'{model}_{policy}_daily.csv',index=False)
        print('Fitted and replayed forecast-error model',model,flush=True)
    pd.DataFrame(results).to_csv(OUT/'residual_sizing_metrics.csv',index=False)
    pd.DataFrame(calibrations).to_csv(OUT/'residual_distribution_calibration.csv',index=False)
    (OUT/'residual_parameters.json').write_text(json.dumps(parameters,indent=2))
    print(pd.DataFrame(results).loc[lambda f:f.cost.eq(1),['model','policy','net_pnl','max_drawdown','daily_hit_ratio']].to_string(index=False))


if __name__=='__main__':run()
