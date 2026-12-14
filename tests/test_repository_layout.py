from pathlib import Path


def test_canonical_package_and_historical_paths():
    from powerforecast import config
    from powerforecast.trading_strategy_inference import DEFAULT

    root = Path(__file__).resolve().parents[1]
    assert config.REPOSITORY_ROOT == root
    assert config.ROOT == root / "code"
    assert config.DATA == root / "data"
    assert DEFAULT == root / "code/reports/model_orchestrations/trading_strategies"
    assert (root / "code/powerforecast").resolve() == root / "src/powerforecast"
