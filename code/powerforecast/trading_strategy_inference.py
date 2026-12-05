"""Offline forecasts and unsigned research sell-order proposals; never executes trades.

Loads only trusted project joblib artifacts. Caller must provide authentic
point-in-time features. Declared timestamps do not authenticate source vintages.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch  # Initialize before numerical libraries on the project Mac.
import joblib
import numpy as np
import pandas as pd

DEFAULT = Path(__file__).resolve().parents[1] / 'reports/model_orchestrations/trading_strategies'


def _load_xgboost(path):
    """Read the frozen model without restoring platform-specific training state."""
    from joblib.numpy_pickle import NumpyUnpickler
    from xgboost import Booster

    class InferenceBooster(Booster):
        def __setstate__(self, state):
            raw = bytes(state['handle']) if state.get('handle') is not None else b''
            key = b'L' + (5).to_bytes(8, 'big') + b'Model'
            if not (raw.startswith(b'{L' + (6).to_bytes(8, 'big') + b'Config')
                    and raw.count(key) == 1 and raw.endswith(b'}}')):
                return super().__setstate__(state)
            model = Booster(model_file=bytearray(raw.split(key, 1)[1][:-1]))
            self.__dict__.update(state, handle=model.handle)
            model.handle = None

    class ModelUnpickler(NumpyUnpickler):
        def find_class(self, module, name):
            if (module, name) == ('xgboost.core', 'Booster'):
                return InferenceBooster
            return super().find_class(module, name)

    with Path(path).open('rb') as stream:
        return ModelUnpickler(str(path), stream, ensure_native_byte_order=True).load()


def as_utc(values):
    if any(pd.Timestamp(x).tzinfo is None for x in values):
        raise ValueError('Every timestamp must include a UTC offset')
    return pd.to_datetime(values, utc=True, errors='raise')


def propose_sell_orders(frame, predicted_rt, predicted_spread, threshold):
    """Frozen historic rule; no clearing price or realized target is read."""
    f = frame[['delivery_start_utc', 'issue_at_utc', 'latest_input_available_at_utc']].copy()
    for col in f:
        f[col] = as_utc(f[col])
    issue, delivery = f.issue_at_utc, f.delivery_start_utc
    if f.isna().any().any() or delivery.duplicated().any():
        raise ValueError('Missing clock or duplicate delivery hour')
    local_issue, local_delivery = issue.dt.tz_convert('America/Chicago'), delivery.dt.tz_convert('America/Chicago')
    if not ((local_issue.dt.hour == 9) & (local_issue.dt.minute == 0) & (local_issue.dt.second == 0)).all():
        raise ValueError('Expected previous-day 09:00 Central issue')
    days = local_delivery.dt.tz_localize(None).dt.normalize()
    issue_days = local_issue.dt.tz_localize(None).dt.normalize()
    if not ((days - issue_days).eq(pd.Timedelta(days=1)) & delivery.gt(issue)).all():
        raise ValueError('Expected next-day delivery')
    if not f.latest_input_available_at_utc.le(issue).all():
        raise ValueError('Unavailable input at decision time')
    if not (local_delivery.dt.minute.eq(0) & local_delivery.dt.second.eq(0)).all():
        raise ValueError('Expected hourly delivery starts')
    f['delivery_date'] = days
    f['hour_ending'] = local_delivery.dt.hour + 1
    f['predicted_rt'] = np.asarray(predicted_rt, dtype=float)
    f['predicted_spread'] = np.asarray(predicted_spread, dtype=float)  # RT minus DA
    if not np.isfinite(f[['predicted_rt', 'predicted_spread']]).all().all() or threshold < 0:
        raise ValueError('Invalid prediction or threshold')
    for _, group in f.groupby('delivery_date'):
        if set(group.hour_ending) != set(range(7, 23)) or len(group) != 16 or group.issue_at_utc.nunique() != 1:
            raise ValueError('Supply exactly HE07–22 for each decision')
    mean_spread = f.groupby('delivery_date').predicted_spread.transform('mean')
    f['research_order_mw'] = -(mean_spread < -threshold - 1.).astype(float)
    f['sell_limit_usd_mwh'] = np.maximum(f.predicted_rt + threshold + 1., -50.)
    f['status'] = 'unsigned research proposal; account sizing and market access required'
    return f


def predict(frame, name, directory=DEFAULT):
    directory = Path(directory)
    manifest = json.loads((directory / 'contract.json').read_text())
    rule = manifest['strategies'][name]
    issue = as_utc(frame.issue_at_utc)
    if not (pd.Timestamp(manifest['training_labels_available_by_utc']) <= issue).all():
        raise ValueError('Frozen model was not trained by forecast issue')
    if not (pd.Timestamp(manifest['frozen_rule_available_by_utc']) <= issue).all():
        raise ValueError('Frozen threshold selection was not completed by forecast issue')
    if name == 'recent_median':
        rt = frame.market_rt_hour_27d_median.to_numpy()
        spread = rt - frame.market_da_hour_27d_median.to_numpy()
    else:
        outputs = {}
        for target in ('rt', 'spread'):
            artifact = directory / rule['artifacts'][target]
            if hashlib.sha256(artifact.read_bytes()).hexdigest() != rule['sha256'][target]:
                raise ValueError('Model artifact checksum mismatch; run git lfs pull if needed')
            bundle = _load_xgboost(artifact) if name == 'xgboost' else joblib.load(artifact)
            design = frame[bundle['features']].apply(pd.to_numeric, errors='raise')
            if np.isinf(design.to_numpy()).any():
                raise ValueError('Infinite feature value')
            outputs[target] = bundle['model'].predict(design)
        rt, spread = outputs['rt'], outputs['spread']
    return propose_sell_orders(frame, rt, spread, rule['threshold_usd_mwh'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['random_forest', 'xgboost', 'recent_median'], required=True)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--models', type=Path, default=DEFAULT)
    a = p.parse_args()
    result = predict(pd.read_csv(a.input), a.model, a.models)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(a.output, index=False)


if __name__ == '__main__':
    main()
