"""Quarter-hour revaluation of a fixed daily peak settlement reference.

The frozen prior-morning forecast is updated with admitted settlement prices.
A residual extrapolation may change unknown quarters; its parameters must be
chosen on the earlier validation year. No futures quotes or fills are inferred.
"""
import numpy as np
import pandas as pd


def valuation_arrays(base, actual, quarter, availability, clocks):
    base, actual = np.asarray(base, float), np.asarray(actual, float)
    quarter, availability, clocks = map(pd.DatetimeIndex, (quarter, availability, clocks))
    if len(base) != 64 or len(actual) != 64 or len(quarter) != 64 or len(availability) != 64:
        raise ValueError('Expected 64 peak quarters')
    if not np.isfinite(base).all() or not np.isfinite(actual).all():
        raise ValueError('Incomplete price or forecast curve')
    if not (availability >= quarter + pd.Timedelta(minutes=15)).all():
        raise ValueError('Price available before delivery interval ends')
    known = availability.asi8[None, :] <= clocks.asi8[:, None]
    count = known.sum(axis=1)
    latest = np.where(known, np.arange(64), -1).max(axis=1)
    residual = np.where(latest >= 0, (actual-base)[np.maximum(latest, 0)], 0.)
    replacement = np.where(known, actual[None, :], base[None, :]).mean(axis=1)
    observed = np.divide((known*actual).sum(axis=1), count,
                         out=np.full(len(clocks), np.nan), where=count > 0)
    return dict(known=known, count=count, latest=latest, residual=residual,
                replacement=replacement, observed=observed,
                final=float(actual.mean()), base=base, actual=actual)


def revised_value(state, coefficient, half_life):
    lead = np.maximum(np.arange(64)[None, :] - state['latest'][:, None], 0)
    correction = coefficient * state['residual'][:, None] * np.exp(-lead*np.log(2)/half_life)
    return state['replacement'] + np.where(~state['known'], correction, 0.).sum(axis=1)/64
