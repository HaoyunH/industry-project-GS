"""Shared seasonality, reference models and scoring."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from .config import PROCESSED
from .experiments import validate_calendar
SEED=17

def canonical_load():
    data = pd.read_parquet(PROCESSED / 'ercot_load_hourly_candidate.parquet')
    data = validate_calendar(data[data.delivery_date.between('2021-01-01','2025-12-31')])
    data['repeat'] = data.hour_ending_label.str.contains('DST', regex=False)
    pieces = []
    for day, group in data.groupby('delivery_date', sort=True):
        group = group.sort_values(['hour_ending','repeat']).copy()
        start = day.tz_localize('America/Chicago').tz_convert('UTC')
        end = (day + pd.Timedelta(days=1)).tz_localize('America/Chicago').tz_convert('UTC')
        grid = pd.date_range(start, end, freq='h', inclusive='left')
        local = grid.tz_convert('America/Chicago')
        expected_he = local.hour + 1
        if len(grid) != len(group) or not np.array_equal(expected_he, group.hour_ending):
            raise ValueError(f'Native label/grid mismatch {day}')
        # Second occurrence follows the source's DST-suffixed native hour.
        expected_repeat = pd.Series(expected_he).duplicated().to_numpy()
        if not np.array_equal(expected_repeat, group.repeat):
            raise ValueError(f'Repeated-hour label mismatch {day}')
        group['delivery_start_utc'] = grid
        group['issue_at_utc'] = (day - pd.Timedelta(days=1) + pd.Timedelta(hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
        pieces.append(group)
    result = pd.concat(pieces).reset_index(drop=True)
    if result.delivery_start_utc.duplicated().any() or not result.delivery_start_utc.diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError('Non-contiguous UTC delivery grid')
    result['target'] = result.ercot_load_mw
    return result

def features(data, mode='calendar'):
    date = pd.to_datetime(data.delivery_date)
    hour = data.hour_ending.to_numpy() - 1
    dow = date.dt.dayofweek.to_numpy()
    month = date.dt.month.to_numpy()
    if mode == 'calendar':
        return np.column_stack([month,dow,hour])
    year_phase = ((date - pd.to_datetime(date.dt.year.astype(str) + '-01-01')).dt.days.to_numpy() + hour / 24) / 365.2425
    values = []
    for phase, count in [(hour / 24, 3), ((dow * 24 + hour) / 168, 3), (year_phase, 4)]:
        for k in range(1, count+1):
            values += [np.sin(2*np.pi*k*phase),np.cos(2*np.pi*k*phase)]
    return np.column_stack(values)

def model_predict(name, train, future, return_bundle=False):
    y = train.target.to_numpy() / 1000
    if name == 'weekday_hour_median':
        means = train.groupby(['weekday','hour']).target.median().rename('_pred')
        return future.join(means, on=['weekday','hour'])._pred.fillna(train.target.mean()).to_numpy()
    mode = 'fourier' if name == 'fourier_ridge' else 'calendar'
    x, xf = features(train, mode), features(future, mode)
    if name == 'fourier_ridge':
        model = make_pipeline(StandardScaler(), Ridge(alpha=10))
    elif name == 'lightgbm_q0.5':
        from lightgbm import LGBMRegressor
        model = LGBMRegressor(n_estimators=150,num_leaves=15,learning_rate=.05,min_child_samples=48,verbosity=-1,n_jobs=2,random_state=SEED,objective='quantile',alpha=.5)
    else:
        raise ValueError(f'Unknown model {name}')
    model.fit(x,y)
    pred = model.predict(xf)
    if return_bundle:
        return {"estimator":model,"training_features":x,"forecast_features":xf,
                "prediction_usd_mwh":pred*1000,"fixed_adjustment_usd_mwh":np.zeros(len(pred)),
                "mode":mode,"feature_map":mode,"price_scale":1000}
    return pred*1000


def score(actual,pred,lower=None,upper=None):
    actual,pred=np.asarray(actual,dtype=float),np.asarray(pred,dtype=float)
    if actual.shape!=pred.shape or actual.ndim!=1 or not len(actual) or not np.isfinite(actual).all() or not np.isfinite(pred).all():
        raise ValueError('Metrics require equal nonempty finite actual/forecast vectors')
    if lower is not None and (not np.isfinite(lower).all() or not np.isfinite(upper).all() or (np.asarray(lower)>np.asarray(upper)).any()):
        raise ValueError('Invalid prediction interval')
    e = pred-actual
    result = {'n':len(e),'mae':float(np.abs(e).mean()),'rmse':float(np.sqrt(np.square(e).mean())),
              'bias':float(e.mean()),'wape':float(np.abs(e).sum()/np.abs(actual).sum())}
    if lower is not None:
        result['coverage90'] = float(((actual >= lower) & (actual <= upper)).mean())
        result['width90'] = float(np.mean(upper-lower))
        for q, value in [(.05,lower),(.95,upper)]:
            delta = np.asarray(actual)-np.asarray(value)
            result[f'pinball_{q}'] = float(np.maximum(q*delta,(q-1)*delta).mean())
    return result

def block_comparison(predictions,track='frozen_calendar'):
    data = predictions[predictions.split.eq('development_2025') & predictions.track.eq(track)]
    rows = []
    rng = np.random.default_rng(SEED)
    for target, group in data.groupby('target_name'):
        pivot = group.assign(loss=(group.prediction-group.actual).abs()).pivot_table(index='delivery_date',columns='model',values='loss',aggfunc='mean')
        validation=predictions[predictions.target_name.eq(target) & predictions.split.eq('validation_2024')]
        selected=validation.assign(loss=(validation.prediction-validation.actual).abs()).groupby('model').loss.mean().idxmin()
        if selected not in pivot:
            continue
        for model in pivot.columns:
            if model == selected:
                continue
            loss = (pivot[selected]-pivot[model]).dropna().to_numpy()
            n, block = len(loss),7
            draws = np.empty(1000)
            for b in range(len(draws)):
                starts = rng.integers(0,n,size=int(np.ceil(n/block)))
                idx = np.concatenate([(s+np.arange(block))%n for s in starts])[:n]
                draws[b] = loss[idx].mean()
            centered = loss-loss.mean()
            variance = np.dot(centered,centered)/n
            for k in range(1,8):
                variance += 2*(1-k/8)*np.dot(centered[k:],centered[:-k])/n
            statistic = loss.mean()/np.sqrt(max(variance,1e-12)/n)
            rows.append({'target':target,'model':model,'reference':selected,'mean_daily_mae_improvement':loss.mean(),
                         'bootstrap_95_low':np.quantile(draws,.025),'bootstrap_95_high':np.quantile(draws,.975),
                         'dm_hac_stat':statistic,'dm_asymptotic_p':2*norm.sf(abs(statistic)),
                         'note':'Reference selected by 2024 validation MAE. Daily mean absolute losses; 7-day circular blocks, HAC lag 7; unadjusted multiple comparisons, exploratory'})
    return pd.DataFrame(rows)
