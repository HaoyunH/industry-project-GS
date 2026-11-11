"""Strict timestamp contracts for forecast-vintage feature inputs."""
import numpy as np
import pandas as pd


def utc_series(values):
    if any(pd.Timestamp(v).tzinfo is None for v in values):
        raise ValueError('Naive timestamps are forbidden; supply explicit UTC offsets')
    return pd.to_datetime(values, utc=True, errors='raise')


def select_vintages(requests, vintages):
    """One requested delivery/issue/feature/location row; only forecasts allowed.

    available_at_utc is an audited original availability timestamp, not the
    date a modern archive was downloaded. Missing/tied revisions fail closed.
    """
    keys = ['delivery_start_utc', 'feature', 'location']
    required = keys + ['published_at_utc', 'available_at_utc', 'value', 'kind', 'source', 'version']
    if not set(required).issubset(vintages.columns):
        raise ValueError('Missing forecast-vintage contract fields')
    v = vintages.copy()
    r = requests.copy()
    for col in ['delivery_start_utc', 'published_at_utc', 'available_at_utc']:
        v[col] = utc_series(v[col])
    for col in ['delivery_start_utc', 'issue_at_utc']:
        r[col] = utc_series(r[col])
    if not v.kind.eq('forecast').all():
        raise ValueError('Realized future values cannot be forecast features')
    if (v.available_at_utc < v.published_at_utc).any() or not np.isfinite(v.value).all():
        raise ValueError('Invalid availability order or nonfinite values')
    if v[['source','version','location','feature']].isna().any().any():
        raise ValueError('Missing source or revision identifiers')
    if v.duplicated(keys + ['available_at_utc','published_at_utc']).any():
        raise ValueError('Ambiguous tied forecast vintages')
    if r.duplicated(keys + ['issue_at_utc']).any():
        raise ValueError('Duplicate forecast requests')
    if (r.delivery_start_utc <= r.issue_at_utc).any():
        raise ValueError('Delivery must be after the forecast issue time')
    r['_request_id'] = np.arange(len(r))
    merged = r.merge(v, on=keys, how='left', validate='many_to_many')
    eligible = merged[(merged.available_at_utc <= merged.issue_at_utc) &
                      (merged.published_at_utc <= merged.issue_at_utc)]
    chosen = eligible.sort_values(['available_at_utc','published_at_utc']).drop_duplicates('_request_id', keep='last')
    if len(chosen) != len(r):
        raise ValueError('Missing information available at the requested issue time')
    return chosen.sort_values('_request_id').drop(columns='_request_id').reset_index(drop=True)


def forecast_net_load(frame):
    fields = ['load_forecast_mw','wind_forecast_mw','solar_forecast_mw']
    if not set(fields).issubset(frame.columns) or frame[fields].isna().any().any():
        raise ValueError('Missing forecast components; actuals are not substitutes')
    return frame[fields[0]] - frame[fields[1]] - frame[fields[2]]
