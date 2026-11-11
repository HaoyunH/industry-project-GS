import pandas as pd
import pytest
from powerforecast.forecast_engine import admissible_price_rows

def test_archive_publication_and_observation_must_both_precede_issue():
    frame=pd.DataFrame({"price_source":["early.zip::sheet","late.zip::sheet","early.zip::sheet"],
                        "delivery_start_utc":pd.to_datetime(["2023-01-01T00:00Z","2023-01-01T01:00Z","2025-01-01T00:00Z"])})
    manifest=[{"file":"early.zip","publication_timestamp_source":"2024-01-01T00:00Z"},
              {"file":"late.zip","publication_timestamp_source":"2025-02-01T00:00Z"}]
    admitted=admissible_price_rows(frame,manifest,"2025-01-01T00:00Z")
    assert admitted.index.tolist()==[0]
    with pytest.raises(ValueError,match="publication metadata"):
        admissible_price_rows(frame,manifest[:1],"2025-01-01T00:00Z")
