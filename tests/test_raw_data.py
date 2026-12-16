"""Verify the committed Kaggle snapshot before running analysis."""

from hashlib import sha256
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data/raw/city_day.csv"


def test_raw_snapshot():
    assert RAW.is_file(), f"Missing {RAW}. See README.md for recovery."
    assert sha256(RAW.read_bytes()).hexdigest() == (
        "0d84b21c3e4878bbad8df362f2ab05f61ad959538dddf5918e714077ed3c1847"
    )


def test_forecasting_inputs():
    data = pd.read_csv(RAW)
    assert {"City", "Date", "AQI"} <= set(data.columns)
    assert data[["City", "Date"]].notna().all().all()
    assert not data.duplicated(["City", "Date"]).any()
    dates = pd.to_datetime(data["Date"], format="%Y-%m-%d", errors="raise")
    observed = dates[data["City"].eq("Kolkata") & data["AQI"].notna()]
    assert observed.sort_values().diff().eq(pd.Timedelta(days=1)).any()
