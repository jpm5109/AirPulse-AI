"""Exercise edge cases on in-memory copies of actual Kaggle rows."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import preprocessing as prep


@pytest.fixture(scope="module")
def raw():
    path = Path(__file__).resolve().parents[1] / "data/raw/city_day.csv"
    return pd.read_csv(path)


def test_snapshot_preserves_readings_and_missing_targets(raw):
    cleaned = prep.clean_air_quality(raw)
    expected = raw.astype({"City": "string", "AQI_Bucket": "string"})
    expected["Date"] = pd.to_datetime(expected.Date)
    expected = expected.sort_values(prep.KEY, ignore_index=True)
    pd.testing.assert_frame_equal(cleaned[prep.RAW_COLUMNS], expected, check_exact=True)
    assert cleaned.AQI.max() == 2049
    assert cleaned.AQI.isna().sum() == 4681
    assert not cleaned.duplicated(prep.KEY).any()
    assert cleaned[prep.CALENDAR].notna().all().all()


def test_invalid_readings_and_zeros(raw):
    sample = raw.head(5).copy()
    sample["PM10"] = ["bad", np.inf, -1, "0", "45.6"]
    result = prep.clean_air_quality(sample)
    assert result.PM10.iloc[:3].isna().all()
    assert result.PM10.iloc[3:].tolist() == [0, 45.6]
    assert sample.PM10.iloc[0] == "bad"


@pytest.mark.parametrize("key,value", [("City", "  "), ("Date", "2019-02-29")])
def test_unusable_keys_fail(raw, key, value):
    with pytest.raises(ValueError, match="invalid Date"):
        prep.clean_air_quality(raw.head(1).assign(**{key: value}))


def test_duplicates(raw):
    row = raw.head(1)
    repeated = pd.concat([row, row.assign(City=" Ahmedabad ")])
    assert len(prep.clean_air_quality(repeated)) == 1
    with pytest.raises(ValueError, match="Conflicting"):
        prep.clean_air_quality(pd.concat([row, row.assign(AQI=1)]))


def test_order_calendar_and_future_independence(raw):
    city = raw.loc[raw.City.eq("Delhi")]
    early = city.iloc[:365].iloc[::-1]
    cleaned = prep.clean_air_quality(early)
    assert cleaned.Date.is_monotonic_increasing
    assert cleaned.weekday.iloc[0] == 3  # Thursday, 2015-01-01
    assert cleaned.year.unique().tolist() == [2015]
    assert cleaned.groupby("month").season.first().tolist() == (
        ["Winter"] * 2 + ["Pre-monsoon"] * 3 + ["Monsoon"] * 4
        + ["Post-monsoon"] * 2 + ["Winter"]
    )
    with_future = prep.clean_air_quality(city)
    pd.testing.assert_frame_equal(cleaned, with_future.head(len(cleaned)))


def test_pairs_exclude_calendar_gaps_city_changes_and_missing_values(raw):
    rows = raw.loc[raw.City.isin(["Delhi", "Kolkata"]) &
                   raw.Date.between("2019-01-01", "2019-01-05")].copy()
    rows = rows.loc[~(rows.City.eq("Delhi") & rows.Date.eq("2019-01-02"))]
    rows.loc[rows.City.eq("Kolkata") & rows.Date.eq("2019-01-03"), "AQI"] = np.nan
    clean = prep.clean_air_quality(rows)
    assert prep.quality_summary(clean)["internal_gap_days"] == 1
    pairs = prep.observed_pairs(clean)
    assert list(zip(pairs.City, pairs.target_date.dt.day)) == [
        ("Delhi", 4), ("Delhi", 5), ("Kolkata", 2), ("Kolkata", 5)
    ]
    # Even adjacent dates across a city boundary cannot form a pair.
    boundary = clean.loc[(clean.City.eq("Delhi") & clean.Date.dt.day.eq(3)) |
                         (clean.City.eq("Kolkata") & clean.Date.dt.day.eq(4))]
    assert prep.observed_pairs(boundary).empty


def test_group_counts_and_split_boundaries(raw):
    clean = prep.clean_air_quality(raw)
    groups = prep.missingness(clean, ["City", "year"])
    assert groups.loc[("Kolkata", 2018), "AQI_pct"] == 22.56
    assert groups.AQI_missing.sum() == clean.AQI.isna().sum()
    splits = prep.kolkata_splits(clean)
    assert splits.eligible_pairs.tolist() == [477, 152, 123]
    assert splits.first_target.dt.strftime("%Y-%m-%d").tolist() == [
        "2018-04-12", "2019-10-01", "2020-03-01"
    ]
    assert (splits.last_target.iloc[:-1].values < splits.first_target.iloc[1:].values).all()
