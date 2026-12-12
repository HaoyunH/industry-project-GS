"""Add daily peak-average accuracy to the frozen hourly forecast evidence.

Does not refit models, select trading rules, or change any account path.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / 'output/trading_physical_history'


def main():
    design = json.loads((ROOT / 'model_grid_design.json').read_text())
    accuracy = pd.read_csv(ROOT / 'forecast_metrics.csv')
    assert len(accuracy) == 1600
    records = []
    columns = ['model', 'split', 'hour_ending', 'delivery_date',
               'predicted_rt', 'rt_price_usd_mwh']
    for year in design['years']:
        for window in design['windows']:
            for group in design['groups']:
                path = ROOT / 'models' / design['input_version'] / str(year) / window / group
                data = pd.read_parquet(path / 'predictions.parquet', columns=columns)
                data = data.loc[data.split.eq('test') & data.hour_ending.between(7, 22)]
                daily = data.groupby(['model', 'delivery_date'])[['predicted_rt', 'rt_price_usd_mwh']].mean()
                error = daily.predicted_rt - daily.rt_price_usd_mwh
                for model, values in error.groupby(level='model'):
                    records.append(dict(year=year, window=window, group=group, model=model,
                                        daily_peak_mae=float(values.abs().mean()),
                                        daily_peak_rmse=float(np.sqrt((values ** 2).mean())),
                                        daily_peak_bias=float(values.mean())))
    derived = pd.DataFrame(records)
    assert len(derived) == 1600
    accuracy = accuracy.drop(columns=[c for c in derived if c.startswith('daily_peak_')], errors='ignore')
    accuracy = accuracy.merge(derived, on=['year', 'window', 'group', 'model'], validate='one_to_one')
    assert accuracy.daily_peak_mae.notna().all()
    accuracy.to_csv(ROOT / 'forecast_metrics.csv', index=False)
    print('Verified daily peak-average errors for all 1600 model/year results.')


if __name__ == '__main__':
    main()
