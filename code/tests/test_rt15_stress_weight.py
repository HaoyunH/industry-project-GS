import pandas as pd

from powerforecast.rt15_stress_weight import apply, weights_for


def test_weight_keeps_dispatch_control_and_stress_gate():
    frame = pd.DataFrame({"dispatch": [300., 310., 320.], "north_sced": [300., 310., 320.],
                          "north_sced_move": [10., -20., 4.], "SystemLambda": [210., 250., 180.],
                          "gap": [600., -40., 200.], "prior_stress_rule": [455., 300., 320.]})
    result, _ = apply(frame, {"pooled": .5, "up": .25, "down": 1.}, include_stress=True)
    assert result.dispatch.tolist() == [300., 310., 320.]
    assert result.fixed_quarter.tolist() == [355., 300., 320.]
    assert result.learned_by_direction.tolist() == [355., 270., 320.]
    assert result.original_stress.tolist() == [455., 300., 320.]


def test_weight_fit_uses_observed_training_directions():
    train = pd.DataFrame({"dispatch": [300., 310.], "gap": [-40., -60.], "actual": [260., 260.]})
    assert weights_for(train) == {"pooled": 1., "down": 1., "up": .25}
