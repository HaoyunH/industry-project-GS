import pytest
from powerforecast.hrrr_grib import temperature_range,validate_response

def test_temperature_index_selects_only_two_meter_field():
    index="1:0:d=2024100606:TMP:surface:24 hour fcst:\n2:100:d=2024100606:TMP:2 m above ground:24 hour fcst:\n3:220:d=2024100606:DPT:2 m above ground:24 hour fcst:\n"
    assert temperature_range(index)==(100,219)
    with pytest.raises(ValueError,match="Ambiguous"):
        temperature_range(index+index)
    with pytest.raises(ValueError,match="missing"):
        temperature_range("<html>not an index</html>")

@pytest.mark.parametrize("status,header",[(200,None),(206,"bytes 99-219/1000"),(206,"bytes 100-220/1000")])
def test_wrong_or_ignored_range_is_rejected_without_reading_full_file(status,header):
    with pytest.raises(ValueError,match="exact"):
        validate_response(status,header,100,219)

def test_exact_range_is_accepted():
    validate_response(206,"bytes 100-219/1000",100,219)
