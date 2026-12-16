"""Structural cleaning for Kaggle's city_day snapshot. No fitted transformations."""

import numpy as np
import pandas as pd

KEY = ["City", "Date"]
POLLUTANTS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2",
              "O3", "Benzene", "Toluene", "Xylene"]
NUMERIC = POLLUTANTS + ["AQI"]
RAW_COLUMNS = KEY + NUMERIC + ["AQI_Bucket"]
CALENDAR = ["year", "month", "weekday", "season"]
SEASONS = (["Winter"] * 2 + ["Pre-monsoon"] * 3 + ["Monsoon"] * 4
           + ["Post-monsoon"] * 2 + ["Winter"])


def parse_measurements(frame):
    """Represent malformed, infinite and negative measurements as missing."""
    values = frame[NUMERIC].apply(pd.to_numeric, errors="coerce").astype(float)
    return values.where(np.isfinite(values) & values.ge(0))


def clean_air_quality(raw):
    """Return a new table with exactly one row per unambiguous city-day."""
    missing = set(RAW_COLUMNS).difference(raw.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    data = raw[RAW_COLUMNS].copy()
    data["City"] = data.City.astype("string").str.strip()
    data["Date"] = pd.to_datetime(data.Date, format="%Y-%m-%d", errors="coerce")
    if data.City.fillna("").eq("").any() or data.Date.isna().any():
        raise ValueError("Blank City or invalid Date. Review the source keys.")
    # Compare source readings before coercion can hide a disagreement.
    data = data.drop_duplicates().copy()
    conflicts = data.duplicated(KEY, keep=False)
    if conflicts.any():
        examples = data.loc[conflicts, KEY].head().to_dict("records")
        raise ValueError(f"Conflicting city-day records: {examples}")
    data[NUMERIC] = parse_measurements(data)
    data["AQI_Bucket"] = data.AQI_Bucket.astype("string").str.strip().replace("", pd.NA)
    data = data.sort_values(KEY, ignore_index=True)
    dates = data.Date.dt
    data["year"] = dates.year
    data["month"] = dates.month
    data["weekday"] = dates.weekday
    data["season"] = data.month.map(dict(enumerate(SEASONS, start=1)))
    return data


def missingness(frame, by):
    """Count absent measurements within observed groups, including all-null fields."""
    groups = frame.groupby(by, observed=True)
    counts = groups[NUMERIC + ["AQI_Bucket"]].count()
    rows = groups.size()
    missing = counts.rsub(rows, axis=0)
    result = missing.add_suffix("_missing").join(
        missing.div(rows, axis=0).mul(100).round(2).add_suffix("_pct")
    )
    result.insert(0, "rows", rows)
    return result


def quality_summary(frame):
    """Comparable diagnostics for the source and the structural output."""
    parsed = parse_measurements(frame)
    dates = pd.to_datetime(frame.Date, format="%Y-%m-%d", errors="coerce")
    ordered = frame.assign(Date=dates).sort_values(KEY)
    gaps = ordered.groupby("City").Date.diff().dt.days.sub(1).clip(lower=0)
    metrics = {
        "rows": len(frame), "columns": len(frame.columns),
        "cities": frame.City.nunique(), "invalid_dates": dates.isna().sum(),
        "exact_duplicates": frame.duplicated().sum(),
        "duplicate_keys": frame.duplicated(KEY).sum(),
        "internal_gap_days": gaps.sum(),
        "out_of_order_steps": dates.groupby(frame.City).diff().dt.days.lt(0).sum(),
        "invalid_numeric_cells": (frame[NUMERIC].notna() & parsed.isna()).sum().sum(),
        "AQI_above_500": parsed.AQI.gt(500).sum(),
        "PM2.5_above_PM10": parsed["PM2.5"].gt(parsed.PM10).sum(),
    }
    for name in frame:
        metrics[f"{name}_missing"] = frame[name].isna().sum()
        metrics[f"{name}_missing_pct"] = round(frame[name].isna().mean() * 100, 3)
    return pd.Series(metrics)


def observed_pairs(clean):
    """Audit persistence eligibility by target date without adding labels to features."""
    prior = clean.groupby("City")[["Date", "AQI"]].shift()
    adjacent = (clean.Date - prior.Date).eq(pd.Timedelta(days=1))
    eligible = adjacent & prior.AQI.notna() & clean.AQI.notna()
    return clean.loc[eligible, KEY].rename(columns={"Date": "target_date"})


def kolkata_splits(clean):
    """Assign only observed Kolkata pairs to fixed calendar windows."""
    pairs = observed_pairs(clean)
    dates = pairs.loc[pairs.City.eq("Kolkata"), "target_date"]
    split = pd.cut(dates, [pd.Timestamp.min, pd.Timestamp("2019-10-01"),
                           pd.Timestamp("2020-03-01"), pd.Timestamp.max],
                   right=False, labels=["train", "validation", "test"])
    return dates.groupby(split.rename("split"), observed=False).agg(
        first_target="min", last_target="max", eligible_pairs="size"
    )
