"""Historical price-label publication checks."""
import pandas as pd
from .availability import utc_series

def admissible_price_rows(frame,manifest,issue):
    issue=utc_series(pd.Series([issue])).iloc[0]
    records={r['file']:pd.Timestamp(r['publication_timestamp_source']).tz_convert('UTC') for r in manifest}
    filenames=frame.price_source.str.split('::').str[0]
    published=filenames.map(records)
    if published.isna().any():
        raise ValueError('Price source lacks original archive publication metadata')
    return frame[(published<=issue)&(frame.delivery_start_utc<issue)].copy()
