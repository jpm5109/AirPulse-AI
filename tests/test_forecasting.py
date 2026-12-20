"""Checks against real Kolkata observations and the exported backtest."""

import joblib
import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (DATA, DAY, MODEL, READINGS, REPORTS, TEST, VALIDATION,
                                     daily_features, periods, supervised)
from src.predict import predict_next_day


@pytest.fixture(scope="module")
def history():
    raw = pd.read_csv(DATA, parse_dates=["Date"])
    return raw[raw.City.isin(["Kolkata", "Delhi"])]


def test_future_changes_and_cross_city_isolation(history):
    cutoff = pd.Timestamp("2019-04-10")
    local = history[history.City.eq("Kolkata") & history.Date.le(cutoff)]
    expected = daily_features(local).loc["Kolkata"]
    changed = history.copy()
    changed.loc[changed.Date.gt(cutoff) | changed.City.eq("Delhi"), READINGS] = np.nan
    for source in (history, changed):
        got = daily_features(source.sample(frac=1, random_state=42)).loc["Kolkata"]
        pd.testing.assert_frame_equal(expected, got.loc[:cutoff], check_exact=True)
    assert not {"target", "AQI_Bucket", "target_date"}.intersection(expected)


def test_gaps_are_not_compressed(history):
    origin = pd.Timestamp("2019-05-12")
    local = history[history.City.eq("Kolkata")].set_index("Date")
    x = daily_features(local.drop(origin - DAY).reset_index()).loc["Kolkata"]
    row = x.loc[origin]
    assert pd.isna(row.AQI_lag1) and pd.isna(row.AQI_mean3) and pd.isna(row.AQI_std7)
    for lag in (3, 7):
        for name in READINGS:
            assert row[f"{name}_lag{lag}"] == local.loc[origin - lag*DAY, name]
    full = daily_features(local.reset_index()).loc["Kolkata"].loc[origin]
    for length in (3, 7):
        observed = local.loc[origin - (length-1)*DAY:origin, "AQI"]
        assert full[f"AQI_mean{length}"] == pytest.approx(observed.mean())
        assert full[f"AQI_std{length}"] == pytest.approx(observed.std())
    sparse, _ = supervised(local.drop(origin - DAY).reset_index())
    assert origin not in sparse.index and origin - DAY not in sparse.index


def test_target_dates_and_training_only_preprocessing(history):
    x, y = supervised(history)
    actual = history[history.City.eq("Kolkata")].set_index("Date").AQI
    np.testing.assert_array_equal(y, actual.loc[x.index])
    np.testing.assert_array_equal(x.AQI, actual.loc[x.index - DAY])
    assert y.notna().all() and x.AQI.notna().all()
    masks = periods(x.index)
    assert [m.sum() for m in masks.values()] == [477, 152, 123]
    assert (sum(m.astype(int) for m in masks.values()) == 1).all()
    assert x.index[masks["validation"]].min() == VALIDATION
    assert x.index[masks["test"]].min() == TEST
    folds = pd.read_csv(REPORTS / "folds.csv")
    assert (folds.train_end < folds.check_start).all()
    assert pd.to_datetime(folds.check_end).max() < VALIDATION
    bundle = joblib.load(MODEL)
    assert set(bundle["models"]) == {"Linear Regression", "Random Forest"}
    for model in bundle["models"].values():
        np.testing.assert_allclose(model.medians, x.loc[masks["train"]].median())
    scores = pd.read_csv(REPORTS / "comparison.csv")
    assert scores.query("period == 'validation'").set_index("model").MAE.idxmin() == bundle["metadata"]["selected"]
    preds = pd.read_csv(REPORTS / "test_predictions.csv", index_col=0, parse_dates=True)
    for name, model in bundle["models"].items():
        np.testing.assert_allclose(model.predict(x.loc[masks["test"]]), preds[name])
        with pytest.raises(ValueError, match="order"):
            model.predict(x.iloc[:, ::-1])
    for row in scores.query("period == 'test'").itertuples():
        err = preds.actual - preds[row.model]
        assert row.MAE == pytest.approx(err.abs().mean())
        assert row.RMSE == pytest.approx(np.sqrt((err**2).mean()))
        assert row.R2 == pytest.approx(1 - (err**2).sum()/((preds.actual-preds.actual.mean())**2).sum())


@pytest.mark.parametrize("name", ["Linear Regression", "Random Forest"])
def test_dashboard_replay(history, name):
    day = TEST - DAY
    full = predict_next_day(history, as_of=day, model=name)
    assert full["model"] == name
    assert full == predict_next_day(history[history.Date <= day], model=name)
    row = pd.read_csv(REPORTS / "test_predictions.csv").iloc[0]
    assert full["target_date"] == row.target_date
    assert full["predicted_aqi"] == pytest.approx(row[full["model"]])
    with pytest.raises(ValueError, match="Unsupported"):
        predict_next_day(history, city="Delhi")
    with pytest.raises(ValueError, match="predates"):
        predict_next_day(history, as_of=VALIDATION)
    with pytest.raises(ValueError, match="Current AQI"):
        predict_next_day(history.assign(AQI=np.nan))


def test_linear_fit_recovers_known_slope_and_intercept():
    from src.models import LinearRegression

    x = np.arange(10).reshape(-1, 1)
    model = LinearRegression().fit(x, 3 * x[:, 0] + 7)
    np.testing.assert_allclose(model.weights, [3])
    assert model.intercept == pytest.approx(7)


def test_tree_split_and_random_forest_reproducibility():
    from src.models import RandomForest, grow_tree, tree_prediction

    x = np.arange(40).reshape(-1, 1)
    y = np.where(x[:, 0] < 20, 1, 9)
    tree = grow_tree(x, y, 1, np.random.default_rng(42))
    np.testing.assert_array_equal([tree_prediction(tree, row) for row in x], y)
    forest = RandomForest(trees=10).fit(x, y)
    estimates = forest.predict(x)
    assert estimates[0] < estimates[-1]
    np.testing.assert_array_equal(estimates, RandomForest(trees=10).fit(x, y).predict(x))
    for row, estimate in zip(x, estimates):
        assert estimate == pytest.approx(np.mean([tree_prediction(t, row) for t in forest.forest]))
