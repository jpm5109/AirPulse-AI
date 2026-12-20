"""Comparable one-step scores, residual diagnostics and validation explanations."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.feature_engineering import REPORTS, ROOT

BASE = "Linear Regression"


def scores(predictions):
    actual = predictions["actual"]
    rows = {}
    for name, pred in predictions.drop(columns="actual").items():
        residual = actual - pred
        rows[name] = dict(n=len(actual), MAE=residual.abs().mean(),
                          RMSE=np.sqrt((residual**2).mean()),
                          R2=1 - (residual**2).sum() / ((actual - actual.mean())**2).sum(),
                          mean_residual=residual.mean(), lag1=residual.autocorr(),
                          p90_abs=residual.abs().quantile(.9))
    result = pd.DataFrame.from_dict(rows, orient="index")
    result.index.name = "model"
    result["MAE_saved"] = result.loc[BASE, "MAE"] - result.MAE
    result["improvement_pct"] = 100 * result.MAE_saved / result.loc[BASE, "MAE"]
    return result


def explain(pipeline, x, y):
    """Measure the validation error increase after shuffling one input."""
    rng = np.random.default_rng(42)
    baseline = np.mean(abs(y - pipeline.predict(x)))
    rows = {}
    for feature in x:
        errors = []
        shuffled = x.copy()
        for _ in range(10):
            shuffled[feature] = rng.permutation(x[feature])
            errors.append(np.mean(abs(y - pipeline.predict(shuffled))) - baseline)
        rows[feature] = dict(increase_MAE=np.mean(errors), sd=np.std(errors))
    importance = pd.DataFrame.from_dict(rows, orient="index").sort_values("increase_MAE", ascending=False)
    importance.to_csv(REPORTS / "importance.csv", index_label="feature")
    return importance


def linear_contributions(linear, training, validation):
    """Exact additive contributions relative to the mean training input."""
    center = linear.transform(training).mean(axis=0)
    values = (linear.transform(validation) - center) * linear.model.weights
    frame = pd.DataFrame(values, index=validation.index, columns=validation.columns)
    frame["base_value"] = linear.model.predict(center)
    np.testing.assert_allclose(frame.sum(axis=1), linear.predict(validation))
    frame.to_csv(REPORTS / "linear_shap.csv")


def charts(test, selected, importance):
    folder = ROOT / "reports/figures"
    folder.mkdir(exist_ok=True, parents=True)
    ink, teal, orange = "#17344b", "#087c77", "#c45121"

    def export(fig, file, title):
        fig.suptitle(title, fontsize=15, weight="bold", color=ink)
        fig.tight_layout(pad=1.6)
        fig.savefig(folder / file, dpi=300, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.plot(test.index, test.actual, color=ink, label="Observed", lw=2)
    ax.plot(test.index, test[selected], color=orange, label=selected, lw=1.5, ls="--")
    ax.legend()
    ax.set(xlabel="Target date", ylabel="AQI (points)")
    ax.grid(axis="y", alpha=.2)
    export(fig, "12_forecast.png", "Kolkata  /  Next-day forecasts on held-out dates")

    error = test.actual - test[selected]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios":[2, 1]})
    ax.bar(test.index, error, color=np.where(error >= 0, teal, orange))
    ax.axhline(0, color=ink, lw=.8)
    ax.set(xlabel="Target date", ylabel="Observed minus forecast (AQI points)")
    ax.tick_params(axis="x", rotation=25)
    bx.hist(error, bins=18, color=teal)
    bx.set(xlabel="Residual (AQI points)", ylabel="Days")
    export(fig, "13_residuals.png", f"Kolkata  /  {selected} test residuals")

    fig, ax = plt.subplots(figsize=(10, 5))
    top = importance.head(10).iloc[::-1]
    ax.barh(top.index, top.increase_MAE, xerr=top.sd, color=teal, ecolor=ink, capsize=3)
    ax.set_xlabel("Increase in validation MAE (AQI points)   ·   bars show ±1 SD across 10 shuffles")
    export(fig, "14_importance.png", f"Kolkata  /  {selected} permutation importance")
