"""Run from the repository root with python -m src.train."""

import hashlib
import json
import platform

import joblib
import numpy as np
import pandas as pd
from src.evaluate import BASE, charts, explain, linear_contributions, scores
from src.models import LinearRegression, RandomForest, Pipeline
from src.feature_engineering import DATA, MODEL, REPORTS, periods, supervised


def tune(x, y):
    """Use the last 240 training targets in four expanding-window checks."""
    folds = []
    for start in range(len(x) - 240, len(x), 60):
        folds.append(dict(train_start=x.index[0], train_end=x.index[start-1],
                          check_start=x.index[start], check_end=x.index[start+59],
                          train_n=start, check_n=60))
    pd.DataFrame(folds).to_csv(REPORTS / "folds.csv", index=False)

    candidates = {
        BASE: (LinearRegression, [{}]),
        "Random Forest": (RandomForest, [{"depth": 3}, {"depth": 5}]),
    }
    models, params, results = {}, {}, []
    for name, (algorithm, settings) in candidates.items():
        trials = []
        for options in settings:
            errors = []
            for fold in folds:
                start = fold["train_n"]
                end = start + fold["check_n"]
                model = Pipeline(algorithm(**options))
                model.fit(x.iloc[:start], y.iloc[:start])
                prediction = model.predict(x.iloc[start:end])
                errors.append(np.mean(abs(y.iloc[start:end] - prediction)))
            row = dict(model=name, settings=json.dumps(options), chosen=False,
                       mean_MAE=np.mean(errors))
            for i, error in enumerate(errors, 1):
                row[f"fold_{i}_MAE"] = error
            trials.append(row)

        best = min(trials, key=lambda row: row["mean_MAE"])
        best["chosen"] = True
        params[name] = json.loads(best["settings"])
        models[name] = Pipeline(algorithm(**params[name])).fit(x, y)
        results.extend(trials)
    pd.DataFrame(results).to_csv(REPORTS / "cv.csv", index=False)
    return models, params


def predict_all(models, x, y):
    frame = y.to_frame("actual")
    for name, model in models.items():
        frame[name] = model.predict(x)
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
    importance = explain(models[selected], x.loc[val], y.loc[val])
    linear_contributions(models[BASE], x.loc[train], x.loc[val])

    # Freeze the choice and its training-only preprocessing before test scoring.
    forest = models["Random Forest"].model
    meta = dict(selected=selected, baseline=BASE, selection="minimum validation MAE",
                supported_cities=["Kolkata"], horizon_days=1, seed=forest.seed, forest_trees=forest.trees,
                features=x.columns.tolist(), dtypes=x.dtypes.astype(str).to_dict(),
                validation_end=str(validation.index.max().date()), parameters=params,
                versions=dict(python=platform.python_version(), pandas=pd.__version__,
                              numpy=np.__version__, joblib=joblib.__version__),
                data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
                periods={k: dict(start=str(x.index[m].min().date()), end=str(x.index[m].max().date()),
                                 rows=int(m.sum())) for k, m in masks.items()})
    joblib.dump({"models": models, "metadata": meta}, MODEL, compress=3)
    held_out = predict_all(models, x.loc[test], y.loc[test])
    for name, model in joblib.load(MODEL)["models"].items():
        np.testing.assert_allclose(model.predict(x.loc[test]), held_out[name])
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
    charts(held_out, selected, importance)
    print("Selected:", selected)
    print(comparison.round(4).to_string())


if __name__ == "__main__":
    main()
