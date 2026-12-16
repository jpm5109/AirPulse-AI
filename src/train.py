"""Run from the repository root with python -m src.train."""

import hashlib
import json
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

from src.evaluate import BASE, Persistence, charts, explain, scores
from src.feature_engineering import DATA, MODEL, REPORTS, periods, supervised

SEED = 42


def candidates():
    return {
        BASE: (Persistence(), {}),
        "Linear Regression": (LinearRegression(), {}),
        "Random Forest": (RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=1),
                          {"model__max_depth": [5, None], "model__min_samples_leaf": [2, 6]}),
        "Gradient Boosting": (GradientBoostingRegressor(random_state=SEED, learning_rate=.05),
                              {"model__max_depth": [1, 2], "model__n_estimators": [60, 120]}),
        "XGBoost": (xgboost.XGBRegressor(random_state=SEED, n_jobs=1, tree_method="hist",
                                         learning_rate=.05, objective="reg:squarederror"),
                    {"model__max_depth": [2, 3], "model__n_estimators": [60, 120]}),
    }


def tune(x, y):
    folds = list(TimeSeriesSplit(n_splits=4, test_size=60).split(x))
    boundaries = []
    for train, check in folds:
        assert x.index[train[-1]] < x.index[check[0]]
        boundaries.append(dict(train_start=x.index[train[0]], train_end=x.index[train[-1]],
                               check_start=x.index[check[0]], check_end=x.index[check[-1]],
                               train_n=len(train), check_n=len(check)))
    pd.DataFrame(boundaries).to_csv(REPORTS / "folds.csv", index=False)
    models, params, results = {}, {}, []
    for name, (estimator, grid) in candidates().items():
        pipe = Pipeline([("median", SimpleImputer(strategy="median", keep_empty_features=True)),
                         ("model", estimator)])
        search = GridSearchCV(pipe, grid, cv=folds, scoring="neg_mean_absolute_error",
                              error_score="raise", n_jobs=1).fit(x, y)
        models[name] = search.best_estimator_
        params[name] = search.best_params_
        for i, settings in enumerate(search.cv_results_["params"]):
            row = dict(model=name, settings=json.dumps(settings), chosen=i == search.best_index_,
                       mean_MAE=-search.cv_results_["mean_test_score"][i])
            for j in range(len(folds)):
                row[f"fold_{j+1}_MAE"] = -search.cv_results_[f"split{j}_test_score"][i]
            results.append(row)
    pd.DataFrame(results).to_csv(REPORTS / "cv.csv", index=False)
    return models, params


def predict_all(models, x, y):
    frame = y.to_frame("actual")
    for name, model in models.items():
        frame[name] = model.predict(x)
    np.testing.assert_array_equal(frame[BASE], x.AQI)
    return frame


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    MODEL.parent.mkdir(exist_ok=True)
    x, y = supervised(pd.read_csv(DATA, parse_dates=["Date"]))
    masks = periods(x.index)
    train, val, test = masks["train"], masks["validation"], masks["test"]
    models, params = tune(x.loc[train], y.loc[train])
    validation = predict_all(models, x.loc[val], y.loc[val])
    validation_scores = scores(validation)
    selected = validation_scores.MAE.idxmin()
    learned = validation_scores.drop(BASE).MAE.idxmin()
    importance = explain(models, learned, x.loc[val], y.loc[val])

    # Freeze the choice and its training-only preprocessing before test scoring.
    meta = dict(selected=selected, best_learned=learned, selection="minimum validation MAE",
                supported_cities=["Kolkata"], horizon_days=1, seed=SEED,
                features=x.columns.tolist(), dtypes=x.dtypes.astype(str).to_dict(),
                validation_end=str(validation.index.max().date()), parameters=params,
                versions=dict(python=platform.python_version(), pandas=pd.__version__,
                              sklearn=sklearn.__version__, xgboost=xgboost.__version__,
                              numpy=np.__version__, joblib=joblib.__version__),
                data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
                periods={k: dict(start=str(x.index[m].min().date()), end=str(x.index[m].max().date()),
                                 rows=int(m.sum())) for k, m in masks.items()})
    joblib.dump({"pipeline": models[selected], "metadata": meta}, MODEL, compress=3)
    joblib.dump(models[learned], MODEL.parent / "best_learned.joblib", compress=3)
    held_out = predict_all(models, x.loc[test], y.loc[test])
    np.testing.assert_allclose(joblib.load(MODEL)["pipeline"].predict(x.loc[test]), held_out[selected])
    np.testing.assert_allclose(joblib.load(MODEL.parent / "best_learned.joblib").predict(x.loc[test]),
                               held_out[learned])
    comparison = pd.concat({"validation": validation_scores, "test": scores(held_out)},
                           names=["period", "model"])
    for name, frame in [("validation", validation), ("test", held_out)]:
        frame.to_csv(REPORTS / f"{name}_predictions.csv")
        frame.drop(columns="actual").rsub(frame.actual, axis=0).to_csv(REPORTS / f"{name}_residuals.csv")
    comparison.to_csv(REPORTS / "comparison.csv")
    meta["metrics"] = comparison.reset_index().to_dict("records")
    # Publish the integrity record last. A partial rerun must not mix old charts
    # and new scores in the historical dashboard.
    artifacts = [MODEL, *(REPORTS / name for name in (
        "comparison.csv", "validation_predictions.csv", "test_predictions.csv", "importance.csv"
    ))]
    meta["artifact_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts}
    temporary = MODEL.parent / "metadata.json.tmp"
    temporary.write_text(json.dumps(meta, indent=2) + "\n")
    temporary.replace(MODEL.parent / "metadata.json")
    charts(held_out, selected, importance, learned)
    print("Selected:", selected)
    print(comparison.round(4).to_string())


if __name__ == "__main__":
    main()
