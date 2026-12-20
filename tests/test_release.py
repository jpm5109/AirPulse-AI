"""Reconcile the published evidence against raw data and exported artifacts."""

import json
from hashlib import sha256

import joblib
import nbformat
import numpy as np
import pandas as pd
from PIL import Image

from src.feature_engineering import DATA, DAY, MODEL, READINGS, REPORTS, ROOT, supervised
from src.predict import predict_from_bundle

REPORT = ROOT / "reports"


def test_notebooks_and_figures():
    books = sorted((ROOT / "notebooks").glob("0[1-5]_*.ipynb"))
    assert len(books) == 5
    for path in books:
        book = nbformat.read(path, 4)
        nbformat.validate(book)
        code = [cell for cell in book.cells if cell.cell_type == "code"]
        assert code and all(cell.execution_count for cell in code)
        assert not any(o.output_type == "error" for cell in code for o in cell.outputs)
    figures = list((REPORT / "figures").glob("*.png"))
    assert len(figures) == 14
    for path in figures:
        with Image.open(path) as image:
            assert min(image.size) > 1000 and round(image.info["dpi"][0]) == 300
            image.verify()


def test_published_descriptive_statistics():
    raw = pd.read_csv(ROOT / "data/raw/city_day.csv", parse_dates=["Date"])
    dictionary = pd.read_csv(REPORT / "data_dictionary.csv", index_col=0)
    np.testing.assert_array_equal(dictionary.missing, raw.isna().sum())
    np.testing.assert_allclose(dictionary.missing_pct, (raw.isna().mean()*100).round(2))
    pre = raw[(raw.City == "Kolkata") & (raw.Date < "2019-10-01")]
    cycle = pre[pre.Date >= "2018-10-01"]
    stats = pd.read_csv(REPORT / "phase2/descriptive_statistics.csv", index_col=[0, 1])
    for scope, data in [("archive", raw), ("kolkata_pre_cutoff", pre), ("kolkata_cycle", cycle)]:
        for field, row in stats.loc[scope].iterrows():
            a = data[field].dropna().to_numpy()
            expected = [len(a), a.mean(), np.median(a), a.var(ddof=1), a.std(ddof=1), a.min(), a.max()]
            expected.extend(np.percentile(a, [1, 5, 10, 25, 50, 75, 90, 95, 99]))
            expected.append(np.percentile(a, 75) - np.percentile(a, 25))
            np.testing.assert_allclose(row, expected)
    seasons = pd.read_csv(REPORT / "phase2/cycle_summary.csv", index_col=0)
    for name, months in zip(["Winter", "Pre-monsoon", "Monsoon", "Post-monsoon"],
                            [[12, 1, 2], [3, 4, 5], [6, 7, 8, 9], [10, 11]]):
        a = cycle[cycle.Date.dt.month.isin(months)].AQI
        np.testing.assert_allclose(seasons.loc[name], [len(a), a.count(), a.mean(), a.median(), a.var(), a.std()])


def test_all_offsets_and_saved_forecasts():
    clean = pd.read_csv(DATA, parse_dates=["Date"])
    city = clean[clean.City == "Kolkata"]
    source = city.set_index("Date")
    x, y = supervised(city)
    origins = x.index - DAY
    assert len(x.columns) == 41
    for field in READINGS:
        for lag in (0, 1, 3, 7):
            col = f"{field}_lag{lag}" if lag else field
            np.testing.assert_allclose(x[col], source[field].reindex(origins - lag*DAY))
    for field in ("AQI", "PM2.5", "PM10"):
        for width in (3, 7):
            window = np.stack([source[field].reindex(origins - i*DAY) for i in range(width)])
            np.testing.assert_allclose(x[f"{field}_mean{width}"], window.mean(0), atol=1e-7)
            np.testing.assert_allclose(x[f"{field}_std{width}"], window.std(0, ddof=1), atol=1e-7)
    np.testing.assert_array_equal(x.month, origins.month)
    np.testing.assert_array_equal(x.weekday, origins.weekday)
    for name, months in [("Pre-monsoon", [3, 4, 5]), ("Monsoon", [6, 7, 8, 9]), ("Post-monsoon", [10, 11])]:
        np.testing.assert_array_equal(x[f"season_{name}"], origins.month.isin(months))
    meta = json.loads((MODEL.parent / "metadata.json").read_text())
    assert meta["data_sha256"] == sha256(DATA.read_bytes()).hexdigest()
    bundle = joblib.load(MODEL)
    assert bundle["metadata"] == {k: v for k, v in meta.items() if k not in {"metrics", "artifact_sha256"}}
    assert x.columns.tolist() == meta["features"]
    assert x.dtypes.astype(str).to_dict() == meta["dtypes"]
    metrics = pd.read_csv(REPORTS / "comparison.csv")
    pd.testing.assert_frame_equal(metrics, pd.DataFrame(meta["metrics"]))
    for split in ("validation", "test"):
        preds = pd.read_csv(REPORTS / f"{split}_predictions.csv", index_col=0, parse_dates=True)
        residuals = pd.read_csv(REPORTS / f"{split}_residuals.csv", index_col=0, parse_dates=True)
        span = meta["periods"][split]
        assert preds.index.equals(pd.date_range(span["start"], span["end"]))
        assert residuals.index.equals(preds.index)
        np.testing.assert_array_equal(preds.actual, y.loc[preds.index])
        assert list(preds) == ["actual", "Linear Regression", "Random Forest"]
        for name, pipeline in bundle["models"].items():
            np.testing.assert_allclose(preds[name], pipeline.predict(x.loc[preds.index]))
        if split == "validation":
            contributions = pd.read_csv(REPORTS / "linear_shap.csv", index_col=0)
            np.testing.assert_allclose(contributions.sum(axis=1), preds["Linear Regression"])
        baseline = np.abs(preds.actual - preds["Linear Regression"]).mean()
        for row in metrics[metrics.period == split].itertuples():
            err = (preds.actual - preds[row.model]).to_numpy()
            np.testing.assert_allclose(residuals[row.model], err, atol=2e-5)
            mae = np.abs(err).mean()
            expected = [len(err), mae, np.sqrt(np.mean(err**2)), 1 - np.mean(err**2)/np.var(preds.actual),
                        err.mean(), np.corrcoef(err[1:], err[:-1])[0, 1], np.percentile(abs(err), 90),
                        baseline - mae, 100*(baseline - mae)/baseline]
            np.testing.assert_allclose(list(row)[3:], expected, atol=1e-5)
        if split == "test":
            for day, predicted in preds[meta["selected"]].items():
                result = predict_from_bundle(city[city.Date < day], bundle)
                assert result["target_date"] == str(day.date())
                np.testing.assert_allclose(result["predicted_aqi"], predicted, atol=1e-7)


def test_reported_scores_and_fold_selection():
    """Keep rounded headline results synchronised with machine-readable outputs."""
    cv = pd.read_csv(REPORTS / "cv.csv")
    fold_errors = cv.filter(regex=r"fold_\d+_MAE")
    assert fold_errors.shape == (3, 4)
    np.testing.assert_allclose(fold_errors.mean(axis=1), cv.mean_MAE)
    chosen = cv[cv.chosen].set_index("model")
    pd.testing.assert_series_equal(chosen.mean_MAE.sort_index(), cv.groupby("model").mean_MAE.min())
    metadata = json.loads((MODEL.parent / "metadata.json").read_text())
    assert chosen.settings.map(json.loads).to_dict() == metadata["parameters"]
    scores = pd.read_csv(REPORTS / "comparison.csv")
    validation = scores[scores.period == "validation"].set_index("model")
    test = scores[scores.period == "test"].set_index("model")
    path = ROOT / "README.md"
    text = path.read_text().replace("**", "")
    for model, row in test.iterrows():
        expected = (f"| {model} | {validation.loc[model, 'MAE']:.2f} | {row.MAE:.2f} | "
                    f"{row.RMSE:.2f} | {row.R2:.4f} | {row.improvement_pct:.2f}% |")
        assert expected in text, (path, expected)
