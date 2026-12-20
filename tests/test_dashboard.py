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
            assert app.metric[0].value == "26.86"
            app.selectbox[0].select("Random Forest").run()
            assert app.metric[0].value == "31.01" and not app.exception


def test_forecast_replay(app):
    navigate(app, "AQI Forecast")
    app.date_input[0].set_value(date(2020, 6, 30)).run()
    expected = pd.read_csv(fe.REPORTS / "test_predictions.csv").iloc[-1]["Linear Regression"]
    html = " ".join(item.proto.body for item in app.get("html"))
    assert f"{expected:.2f}" in html and category(expected)[0] in html
    assert "01 Jul 2020" in html
    app.main.radio[0].set_value("Random Forest").run()
    expected = pd.read_csv(fe.REPORTS / "test_predictions.csv").iloc[-1]["Random Forest"]
    assert any(f"{expected:.2f}" in item.proto.body for item in app.get("html"))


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


def test_swapped_evaluation_period_is_blocked(app, monkeypatch, tmp_path):
    for name in ("comparison.csv", "importance.csv"):
        (tmp_path / name).write_bytes((fe.REPORTS / name).read_bytes())
    (tmp_path / "test_predictions.csv").write_bytes((fe.REPORTS / "validation_predictions.csv").read_bytes())
    monkeypatch.setattr(fe, "REPORTS", tmp_path)
    navigate(app, "Model Performance")
    assert "test_predictions.csv differs" in app.error[0].value
    assert not app.metric and not app.get("plotly_chart")


def test_replay_rejects_stale_snapshot(app, monkeypatch, tmp_path):
    rows = pd.read_csv(fe.DATA)
    rows.loc[rows.City.eq("Kolkata") & rows.Date.eq("2020-02-29"), "PM10"] = float("nan")
    altered = tmp_path / "alternate.csv"
    rows.to_csv(altered, index=False)
    monkeypatch.setattr(fe, "DATA", altered)
    navigate(app, "AQI Forecast")
    assert "Cleaned data differs" in app.error[0].value
    assert not app.get("plotly_chart")


def test_wrong_bundle_is_rejected_before_loading(app, monkeypatch, tmp_path):
    import joblib

    (tmp_path / "metadata.json").write_bytes((fe.MODEL.parent / "metadata.json").read_bytes())
    alternate = tmp_path / fe.MODEL.name
    alternate.write_bytes(fe.MODEL.read_bytes()[:-1])
    monkeypatch.setattr(fe, "MODEL", alternate)
    monkeypatch.setattr(joblib, "load", lambda *args: pytest.fail("Unverified bundle loaded"))
    navigate(app, "AQI Forecast")
    assert "Model differs" in app.error[0].value
    assert not app.get("plotly_chart")


def test_dark_default_and_session_theme_switch(app):
    def dark():
        return any("--canvas: #080f25" in item.value for item in app.markdown)

    assert app.sidebar.toggle[0].value and dark()
    navigate(app, "Air Quality Analytics")
    app.selectbox[0].select("Delhi").run()
    app.sidebar.toggle[0].set_value(False).run()
    assert not dark() and app.selectbox[0].value == "Delhi"
    navigate(app, "AQI Forecast")
    assert not dark() and not app.sidebar.toggle[0].value
    app.sidebar.toggle[0].set_value(True).run()
    assert dark() and not app.exception
