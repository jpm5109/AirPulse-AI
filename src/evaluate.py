"""Comparable one-step scores, residual diagnostics and validation explanations."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from xgboost import DMatrix

from src.feature_engineering import REPORTS, ROOT

BASE = "Persistence"


def scores(predictions):
    actual = predictions["actual"]
    rows = {}
    for name, pred in predictions.drop(columns="actual").items():
        residual = actual - pred
        rows[name] = dict(n=len(actual), MAE=mean_absolute_error(actual, pred),
                          RMSE=root_mean_squared_error(actual, pred), R2=r2_score(actual, pred),
                          mean_residual=residual.mean(), lag1=residual.autocorr(),
                          p90_abs=residual.abs().quantile(.9))
    result = pd.DataFrame.from_dict(rows, orient="index")
    result.index.name = "model"
    result["MAE_saved"] = result.loc[BASE, "MAE"] - result.MAE
    result["improvement_pct"] = 100 * result.MAE_saved / result.loc[BASE, "MAE"]
    return result


def explain(models, name, x, y):
    """Importance uses validation only. XGBoost exposes exact TreeSHAP natively."""
    imp = permutation_importance(models[name], x, y, scoring="neg_mean_absolute_error",
                                 random_state=42, n_repeats=10)
    importance = pd.DataFrame({"increase_MAE": imp.importances_mean, "sd": imp.importances_std},
                              index=x.columns).sort_values("increase_MAE", ascending=False)
    importance.to_csv(REPORTS / "importance.csv", index_label="feature")
    xgb = models["XGBoost"]
    matrix = DMatrix(xgb[:-1].transform(x))
    values = xgb[-1].get_booster().predict(matrix, pred_contribs=True)
    np.testing.assert_allclose(values.sum(axis=1), xgb.predict(x), rtol=1e-5, atol=.001)
    shap = pd.DataFrame(values, index=x.index, columns=[*x.columns, "base_value"])
    shap.to_csv(REPORTS / "xgb_shap.csv")
    shap[x.columns].abs().mean().sort_values(ascending=False).to_csv(
        REPORTS / "xgb_mean_abs_shap.csv", index_label="feature", header=["mean_abs_SHAP"])
    return importance


def charts(test, selected, importance, explained):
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
    export(fig, "14_importance.png", f"Kolkata  /  {explained} permutation importance")


class Persistence(RegressorMixin, BaseEstimator):
    """The first input column is measured AQI on the forecast origin."""

    def fit(self, x, y):
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, x):
        return x[:, 0]
