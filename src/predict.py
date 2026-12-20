"""Dashboard inference using a trusted, locally generated Joblib artifact."""

import joblib
import pandas as pd

from src.feature_engineering import DAY, MODEL, daily_features


def predict_next_day(history, city="Kolkata", as_of=None, model_path=MODEL, model=None):
    """Forecast from cleaned observations up to an explicit date or latest city day."""
    bundle = joblib.load(model_path)
    return predict_from_bundle(history, bundle, city, as_of, model)


def predict_from_bundle(history, bundle, city="Kolkata", as_of=None, model=None):
    """Apply an already loaded pipeline with the same point-in-time checks."""
    meta = bundle["metadata"]
    if city not in meta["supported_cities"]:
        raise ValueError(f"Unsupported city: {city}")
    local = history.loc[history.City.eq(city)].copy()
    local["Date"] = pd.to_datetime(local.Date)
    day = local.Date.max() if as_of is None else pd.Timestamp(as_of)
    if not local.Date.eq(day).any():
        raise ValueError("No observation for forecast origin")
    if day < pd.Timestamp(meta["validation_end"]):
        raise ValueError("Forecast origin predates completion of model selection")
    x = daily_features(local.loc[local.Date <= day]).loc[city].tail(1)
    if x.AQI.isna().any():
        raise ValueError("Current AQI is required")
    if list(x.columns) != meta["features"]:
        raise ValueError("Feature schema differs from the trained model")
    if model is None:
        model = meta["selected"]
    if model not in bundle["models"]:
        raise ValueError(f"Unsupported model: {model}")
    value = bundle["models"][model].predict(x)[0]
    return {"city": city, "origin": day.date().isoformat(),
            "target_date": (day + DAY).date().isoformat(),
            "predicted_aqi": float(value), "model": model}
