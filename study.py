"""Backtest German day-ahead solar generation against seasonal baselines."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from study_support import REPORT, figure, report, save, snapshot, timed_load


SOURCE = "Source: Open Power System Data 2020-10-06, ENTSO-E actual German solar generation."
TARGET = "DE_solar_generation_actual"
FEATURES = ["hour", "week_sin", "week_cos", "lag24", "lag48", "lag168", "week_median"]


def load():
    records = pd.read_csv(snapshot("opsd.csv"), usecols=["utc_timestamp", TARGET], parse_dates=["utc_timestamp"])
    indexed = records.set_index("utc_timestamp").sort_index()
    if not indexed.index.is_unique:
        raise ValueError("Duplicate UTC hours in the OPSD package.")
    return indexed.loc["2015":"2019", TARGET].asfreq("h").where(lambda values: values.ge(0))


def features(series):
    panel = series.rename("observed").to_frame()
    panel["hour"] = panel.index.hour
    radians = 2 * np.pi * panel.index.day_of_year / 365.25
    panel["week_sin"], panel["week_cos"] = np.sin(radians), np.cos(radians)
    for lag in (24, 48, 168):
        panel[f"lag{lag}"] = series.shift(lag)
    panel["week_median"] = pd.concat([series.shift(24 * day) for day in range(1, 8)], axis=1).median(axis=1, skipna=False)
    return panel.dropna()


def benchmark(panel):
    train, validation, evaluation = [panel.loc[stamp].copy() for stamp in (
        slice("2015", "2017"), slice("2018", "2018"), slice("2019", "2019"),
    )]
    model = HistGradientBoostingRegressor(
        max_iter=125, max_leaf_nodes=15, l2_regularization=6, min_samples_leaf=40, random_state=13,
    ).fit(train[FEATURES], train.observed)
    profile = train.groupby([train.index.month, "hour"])["observed"].median()
    models = ["Yesterday", "Climatology", "Boosted lags"]
    for split in (validation, evaluation):
        index = pd.MultiIndex.from_arrays([split.index.month, split.hour], names=profile.index.names)
        split["Climatology"] = profile.reindex(index).to_numpy()
        split["Yesterday"] = split.lag24
        split["Boosted lags"] = model.predict(split[FEATURES]).clip(min=0)
        split["daylight"] = np.where(split["Climatology"] >= 50, "Daylight profile", "Low-sun profile")
    best = min(models, key=lambda label: (validation[label] - validation.observed).abs().mean())
    validation["error"] = (validation[best] - validation.observed).abs()
    bands = validation.groupby("daylight").error.quantile(.9)
    evaluation["forecast"] = evaluation[best]
    evaluation["residual"] = evaluation.observed - evaluation.forecast
    evaluation["radius"] = evaluation.daylight.map(bands)
    evaluation["low"] = (evaluation.forecast - evaluation.radius).clip(lower=0)
    evaluation["high"] = evaluation.forecast + evaluation.radius
    evaluation["covered"] = evaluation.observed.between(evaluation.low, evaluation.high)
    scores = {name: float((evaluation[name] - evaluation.observed).abs().mean()) for name in models}
    return evaluation, {"selected": best, "train_hours": len(train), "calibration_hours": len(validation),
                        "test_hours": len(evaluation), "mae_mw": scores, "p90_radius_mw": bands.to_dict(),
                        "coverage": evaluation.groupby("daylight").covered.mean().to_dict()}


def render(test):
    fig, ax = figure("Day-ahead solar generation in a variable April week", "UTC delivery hour", "Generation (MW)")
    sample = test.loc["2019-04-01":"2019-04-07"]
    ax.plot(sample.index, sample.observed, label="Actual", color="#253447")
    ax.plot(sample.index, sample.forecast, label="Selected forecast", color="#167a6a")
    ax.fill_between(sample.index, sample.low, sample.high, color="#b5dbcc", alpha=.55, label="90% calibration band")
    ax.legend()
    save(fig, "april-forecast", SOURCE)
    fig, ax = figure("Mean absolute error by hour of day", "UTC hour", "MAE (MW)")
    for label in ("Yesterday", "Climatology", "Boosted lags"):
        (test[label] - test.observed).abs().groupby(test.hour).mean().plot(ax=ax, label=label)
    ax.legend()
    save(fig, "hourly-error", SOURCE)
    fig, ax = figure("Seasonal generation profile in the withheld year", "UTC hour", "Delivery month")
    profile = test.groupby([test.index.month, "hour"])["observed"].mean().unstack("hour")
    image = ax.imshow(profile, aspect="auto", cmap="YlGnBu", extent=[-.5, 23.5, 12.5, .5])
    fig.colorbar(image, ax=ax, label="Average generation (MW)")
    save(fig, "solar-profile", SOURCE)
    fig, ax = figure("Residual distributions by generation profile", "Actual minus predicted (MW)", "Density")
    for name, group in test.groupby("daylight"):
        ax.hist(group.residual, bins=45, alpha=.6, label=name, density=True)
    ax.legend()
    save(fig, "residual-density", SOURCE)
    fig, ax = figure("Empirical coverage across the withheld year", "Month", "Share within interval")
    test.groupby(test.index.month).covered.mean().plot(ax=ax, marker="o", color="#167a6a")
    ax.axhline(.9, linestyle="--", color="#6c6c6c", label="Nominal 90%")
    ax.legend()
    save(fig, "interval-coverage", SOURCE)
    fig, ax = figure("Generation ramp tracking during daylight", "Actual hourly change (MW)", "Forecast hourly change (MW)")
    adjacent = test.index.to_series().diff().eq(pd.Timedelta(hours=1))
    daylight = test.daylight.eq("Daylight profile") & adjacent
    ax.scatter(test.observed.diff()[daylight], test.forecast.diff()[daylight], s=9, alpha=.25, color="#167a6a")
    ax.axline((0, 0), slope=1, color="#6c6c6c", linestyle="--")
    save(fig, "generation-ramps", SOURCE)


def run():
    test, results = benchmark(features(timed_load(load)))
    render(test)
    test.resample("D")[["observed", "forecast", "Yesterday", "Climatology", "Boosted lags"]].sum(min_count=1).to_csv(
        REPORT / "daily.csv", float_format="%.2f",
    )
    report(results)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
