"""Cross-check the published tables against the cleaned daily observations."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "reports/phase2"


def load_data():
    return pd.read_csv(ROOT / "data/processed/cleaned_air_quality.csv", parse_dates=["Date"])


def test_matched_dates_and_daily_means():
    daily = pd.read_csv(TABLES / "matched_2019_daily.csv", index_col="Date", parse_dates=True)
    assert daily.index.equals(pd.date_range("2019-01-01", "2019-12-31"))
    assert list(daily) == ["Kolkata", "Delhi", "Mumbai"]
    raw = load_data().pivot(index="Date", columns="City", values="AQI")
    np.testing.assert_array_equal(daily, raw.loc[daily.index, daily.columns])
    summary = pd.read_csv(TABLES / "matched_2019_summary.csv", index_col="City")
    np.testing.assert_allclose(summary["mean"], daily.mean())
    np.testing.assert_allclose(summary["median"], daily.median())


def test_pairwise_coverage_and_ranks():
    data = load_data()
    train = data[(data.City == "Kolkata") & (data.Date < "2019-10-01")]
    report = pd.read_csv(TABLES / "aqi_correlations.csv", index_col=0)
    for field, row in report.iterrows():
        paired = train[[field, "AQI"]].dropna()
        assert len(paired) == row.n
        np.testing.assert_allclose(row.pearson, np.corrcoef(paired.T)[0, 1])
        np.testing.assert_allclose(row.spearman, spearmanr(paired).statistic)


def test_hac_contrast_from_daily_weights():
    data = load_data()
    sample = data[(data.City == "Kolkata") & data.Date.between("2018-10-01", "2019-09-30")]
    assert sample.Date.tolist() == list(pd.date_range("2018-10-01", "2019-09-30"))
    assert sample.AQI.notna().all()
    winter = sample.month.isin([12, 1, 2])
    monsoon = sample.month.between(6, 9)
    weights = winter / winter.sum() - monsoon / monsoon.sum()
    difference = weights @ sample.AQI
    # Compute the Bartlett variance directly without the OLS implementation.
    errors = sample.AQI - sample.groupby("season").AQI.transform("mean")
    u = (weights * errors).to_numpy()
    variance = u @ u + 2 * sum((1 - h / 15) * (u[h:] @ u[:-h]) for h in range(1, 15))
    se = np.sqrt(variance * len(u) / (len(u) - 4))
    result = pd.read_csv(TABLES / "winter_monsoon_test.csv").iloc[0]
    assert result.lag_days == 14
    np.testing.assert_allclose([result.effect, result.se, result.z], [difference, se, difference / se])
    np.testing.assert_allclose([result.low, result.high], norm.interval(.95, loc=difference, scale=se))
    np.testing.assert_allclose(result.p_two_sided, 2 * norm.sf(abs(difference / se)), atol=0)
