"""Exercise the Streamlit app against the real artifacts without a browser."""

from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.visualizations import category
from src import feature_engineering as fe

APP = Path(__file__).resolve().parents[1] / "dashboard/app.py"


@pytest.fixture
def app():
    return AppTest.from_file(str(APP), default_timeout=20).run()


def navigate(app, page):
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception


def test_navigation_and_filters(app):
    assert app.metric[0].value == "26"
    for name, count in [("Air Quality Analytics", 4), ("City Comparison", 1),
                        ("Statistical Insights", 1), ("AQI Forecast", 1),
                        ("Model Performance", 3), ("Overview", 2)]:
        navigate(app, name)
        assert not app.error and len(app.get("plotly_chart")) == count
        if name == "Air Quality Analytics":
            app.selectbox[0].select("Delhi").run()
            app.selectbox[1].select("PM10").run()
            assert not app.exception and app.metric
        if name == "City Comparison":
            assert app.dataframe[0].value.Days.tolist() == [365] * 3
            app.multiselect[0].set_value(["Kolkata", "Aizawl"]).run()
            assert app.warning and not app.dataframe
        if name == "Model Performance":
            app.main.radio[0].set_value("Validation").run()
            app.selectbox[0].select("XGBoost").run()
            assert app.metric[0].value == "26.86" and not app.exception


def test_forecast_replay(app):
    navigate(app, "AQI Forecast")
    app.date_input[0].set_value(date(2020, 6, 30)).run()
    expected = pd.read_csv(fe.REPORTS / "test_predictions.csv").iloc[-1]["Linear Regression"]
    html = " ".join(item.proto.body for item in app.get("html"))
    assert f"{expected:.2f}" in html and category(expected)[0] in html
    assert "01 Jul 2020" in html


def test_unavailable_inputs(app, monkeypatch, tmp_path):
    missing = tmp_path / "unavailable"
    with monkeypatch.context() as patch:
        patch.setattr(fe, "MODEL", missing)
        navigate(app, "AQI Forecast")
        assert app.error and not app.get("plotly_chart")
    with monkeypatch.context() as patch:
        patch.setattr(fe, "DATA", missing)
        navigate(app, "Overview")
        assert app.error and not app.metric
    sample = pd.read_csv(fe.DATA)
    path = tmp_path / "short.csv"
    sample.loc[(sample.City == "Kolkata") & (sample.Date == "2020-02-29")].to_csv(path, index=False)
    monkeypatch.setattr(fe, "DATA", path)
    navigate(app, "AQI Forecast")
    assert app.warning and not app.get("plotly_chart")


def test_indian_aqi_boundaries():
    assert [category(x)[0] for x in (50, 51, 100, 101, 200, 201, 300, 301, 400, 401)] == [
        "Good", "Satisfactory", "Satisfactory", "Moderate", "Moderate",
        "Poor", "Poor", "Very Poor", "Very Poor", "Severe"]
