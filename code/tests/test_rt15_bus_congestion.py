import pandas as pd

from powerforecast.rt15_bus_congestion import bus_groups, bus_stats


def test_hub_prices_weight_hub_bus_groups_equally():
    mapping = pd.DataFrame({
        "ELECTRICAL_BUS": ["a", "b", "c", "d", "e", "f"],
        "HUB_BUS_NAME": ["near", "near", "far", "south", "houston", "west"],
        "HUB": ["HB_NORTH"] * 3 + ["HB_SOUTH", "HB_HOUSTON", "HB_WEST"],
    })
    prices = pd.DataFrame({"ElectricalBus": ["a", "b", "c", "d", "e", "f"],
                           "CappedLMP": [0, 40, 80, 30, 50, 40]})
    groups = bus_groups(mapping, prices)
    values = bus_stats(groups)
    assert values["bus_north_mean"] == 50
    assert values["bus_north_vs_peers"] == 10
    assert values["bus_north_fraction_above_peers_20"] == .5
    assert bus_groups(mapping, prices.loc[prices.ElectricalBus.ne("c")]) is None
