"""Inference: load the trained pipeline once and value properties.

Every valuation carries an interval calibrated out-of-fold at training time (not a fixed +/-5%),
and a warning for each input that lies outside the range the model was trained on.
"""

import json
from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pydantic import ValidationError

from . import config
from .schemas import FEATURE_COLUMNS, INPUT_COLUMNS, RANGE_CHECKED, Property, city_of


class InvalidPropertyError(ValueError):
    """Raised when a property record does not match the input contract."""


def _read_json(path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def load_model_assets():
    """Loads (pipeline, metrics, feature importances) once per process."""
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at {config.MODEL_PATH}. Run `python -m house_price.train` first.")
    return joblib.load(config.MODEL_PATH), _read_json(config.METRICS_PATH), _read_json(config.FEATURE_IMPORTANCE_PATH)


@lru_cache(maxsize=1)
def model_metadata() -> dict[str, Any]:
    return _read_json(config.MODEL_METADATA_PATH) or {}


def interval_ratios() -> tuple[float, float, float] | None:
    """(low_ratio, high_ratio, nominal_coverage), or None for a model trained without one."""
    _, metrics, _ = load_model_assets()
    iv = (metrics or {}).get("interval")
    if not iv:
        return None
    return iv["low_ratio"], iv["high_ratio"], iv["nominal_coverage"]


def format_currency_inr(price_lakhs: float) -> str:
    """Formats price in ₹ Lakhs or ₹ Crores."""
    if price_lakhs >= 100:
        return f"₹{price_lakhs / 100.0:.2f} Crores"
    return f"₹{price_lakhs:.2f} Lakhs"


def validate_property(p: dict[str, Any]) -> dict[str, Any]:
    try:
        clean = Property.model_validate(p).model_dump()
    except ValidationError as e:
        raise InvalidPropertyError(str(e)) from e
    clean["City"] = city_of(clean["Location"])
    return clean


def extrapolation_warnings(p: dict[str, Any]) -> list[str]:
    _, metrics, _ = load_model_assets()
    ranges = (metrics or {}).get("training_ranges") or {}
    out = []
    for col in RANGE_CHECKED:
        if col in ranges:
            lo, hi = ranges[col]
            if not lo <= p[col] <= hi:
                out.append(f"{col}={p[col]:g} is outside the training range [{lo:g}, {hi:g}]; treat the estimate with caution")
    return out


def _frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


def _band(price: float) -> tuple[float, float]:
    iv = interval_ratios()
    if iv is None:
        return price, price
    return price * iv[0], price * iv[1]


def predict_house_price(property_data: dict[str, Any]) -> dict[str, Any]:
    """Validates and values one property."""
    clean = validate_property(property_data)
    model, _, _ = load_model_assets()
    price = float(model.predict(_frame([clean]))[0])
    low, high = _band(price)
    per_sqft = price * 100_000.0 / clean["Area_sqft"]
    iv = interval_ratios()
    return {
        "predicted_price_lakhs": round(price, 2),
        "formatted_price": format_currency_inr(price),
        "low_estimate_lakhs": round(low, 2),
        "high_estimate_lakhs": round(high, 2),
        "interval_coverage": iv[2] if iv else None,
        "price_range_formatted": f"{format_currency_inr(low)} — {format_currency_inr(high)}",
        "price_per_sqft": round(per_sqft, 2),
        "formatted_sqft_rate": f"₹{int(per_sqft):,}/sq.ft",
        "warnings": extrapolation_warnings(clean),
    }


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Values every row. Extra columns (IDs, a City column) are kept but not used: City is always derived from Location."""
    if len(df) > config.MAX_BATCH_ROWS:
        raise InvalidPropertyError(f"batch has {len(df)} rows; the limit is {config.MAX_BATCH_ROWS}")
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise InvalidPropertyError(f"missing columns: {', '.join(missing)}")
    rows = []
    for i, rec in enumerate(df[INPUT_COLUMNS].to_dict(orient="records")):
        try:
            rows.append(validate_property(rec))
        except InvalidPropertyError as e:
            raise InvalidPropertyError(f"row {i}: {e}") from e
    model, _, _ = load_model_assets()
    prices = model.predict(_frame(rows)).astype(float)
    iv = interval_ratios()
    lo, hi = (iv[0], iv[1]) if iv else (1.0, 1.0)
    out = df.copy()
    out["Predicted_Price_Lakhs"] = np.round(prices, 2)
    out["Low_Estimate_Lakhs"] = np.round(prices * lo, 2)
    out["High_Estimate_Lakhs"] = np.round(prices * hi, 2)
    out["Formatted_Price"] = [format_currency_inr(p) for p in prices]
    out["Price_Per_Sqft"] = np.round(prices * 100_000.0 / out["Area_sqft"].astype(float), 0)
    out["Extrapolated"] = [bool(extrapolation_warnings(r)) for r in rows]
    return out


if __name__ == "__main__":
    sample = {
        "Location": "Chennai - Anna Nagar", "Area_sqft": 1500, "Bedrooms": 3, "Bathrooms": 2, "Age_years": 8,
        "Furnishing": "Semi-Furnished", "Parking_spaces": 1, "Floor_level": 4, "Total_Floors": 12,
    }  # fmt: skip
    print(json.dumps(predict_house_price(sample), indent=2))
