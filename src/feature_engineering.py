"""Calendar-aligned, end-of-day AQI features shared by training and inference."""

from pathlib import Path

import pandas as pd

from src.preprocessing import KEY, SEASONS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/cleaned_air_quality.csv"
MODEL = ROOT / "models/kolkata.joblib"
REPORTS = ROOT / "reports/phase3"
READINGS = ["AQI", "PM2.5", "PM10", "NO2", "O3", "CO"]
DAY = pd.Timedelta(days=1)
VALIDATION = pd.Timestamp("2019-10-01")
TEST = pd.Timestamp("2020-03-01")


def daily_features(history):
    """Return one feature row per original key. Never construct labels here."""
    data = history[KEY + READINGS].copy()
    data["Date"] = pd.to_datetime(data.Date, errors="raise")
    if data[KEY].isna().any().any() or data.duplicated(KEY).any():
        raise ValueError("Expected unique non-null City and Date keys")
    if not data.Date.eq(data.Date.dt.normalize()).all():
        raise ValueError("Expected calendar dates without times")
    parts = []
    for city, group in data.groupby("City"):
        # A missing calendar day remains a hole, even for irregular inputs.
        original = group.set_index("Date")[READINGS].sort_index()
        daily = original.asfreq("D")
        features = daily.copy()
        for lag in (1, 3, 7):
            features = features.join(daily.shift(lag).add_suffix(f"_lag{lag}"))
        for days in (3, 7):
            window = daily[["AQI", "PM2.5", "PM10"]].rolling(days, min_periods=days)
            features = features.join(window.mean().add_suffix(f"_mean{days}"))
            features = features.join(window.std().add_suffix(f"_std{days}"))
        dates = features.index
        features["month"] = dates.month
        features["weekday"] = dates.weekday
        season = features.month.map(dict(enumerate(SEASONS, 1)))
        # Winter is the reference season. All columns exist even for short histories.
        for label in ("Pre-monsoon", "Monsoon", "Post-monsoon"):
            features[f"season_{label}"] = season.eq(label).astype(int)
        parts.append(features.loc[original.index].assign(City=city).reset_index())
    return pd.concat(parts, ignore_index=True).set_index(KEY)


def supervised(history, city="Kolkata"):
    """Use target dates as the index. Require measured AQI on both t and t+1."""
    x = daily_features(history.loc[history.City.eq(city)]).loc[city]
    actual = x.AQI.rename("target")
    x.index = (x.index + DAY).rename("target_date")
    actual = actual.reindex(x.index)
    valid = x.AQI.notna() & actual.notna()
    return x.loc[valid], actual.loc[valid]


def periods(index):
    return {"train": index < VALIDATION,
            "validation": (index >= VALIDATION) & (index < TEST),
            "test": index >= TEST}
