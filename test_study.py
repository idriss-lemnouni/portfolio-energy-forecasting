import pandas as pd
from study import TARGET, features, load

def test_solar_backtest_uses_only_lagged_generation():
    clock = pd.date_range("2019-01-01", periods=220, freq="h", tz="UTC")
    series = pd.Series(range(len(clock)), index=clock)
    a = features(series).iloc[-1]
    changed = series.copy()
    changed.iloc[-1] = 100000
    b = features(changed).iloc[-1]
    assert a.drop("observed").equals(b.drop("observed"))
    assert a.lag24 == series.iloc[-25]

def test_power_times_remain_regular_and_utc():
    energy = load()
    assert energy.name == TARGET and str(energy.index.tz) == "UTC"
    assert energy.index.freqstr.lower() == "h"
    assert energy.dropna().min() >= 0
