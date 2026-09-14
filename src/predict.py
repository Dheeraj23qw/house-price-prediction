"""Inference module for House Price Valuation."""

import os
import sys
import json
import joblib
import pandas as pd
import numpy as np
from typing import Dict, Any, Union

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessor import HousingFeatureEngineer  # Required for joblib unpickling

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "house_price_pipeline.joblib")
METRICS_PATH = os.path.join(PROJECT_ROOT, "models", "model_metrics.json")
FEATURE_IMPORTANCE_PATH = os.path.join(PROJECT_ROOT, "models", "feature_importances.json")

_MODEL = None
_METRICS = None
_FEATURE_IMPORTANCES = None


def load_housing_model_assets():
    """Loads model and metadata assets."""
    global _MODEL, _METRICS, _FEATURE_IMPORTANCES
    if _MODEL is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Run src/train.py first.")
        _MODEL = joblib.load(MODEL_PATH)
        
    if _METRICS is None and os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            _METRICS = json.load(f)
            
    if _FEATURE_IMPORTANCES is None and os.path.exists(FEATURE_IMPORTANCE_PATH):
        with open(FEATURE_IMPORTANCE_PATH, "r") as f:
            _FEATURE_IMPORTANCES = json.load(f)
            
    return _MODEL, _METRICS, _FEATURE_IMPORTANCES


def format_currency_inr(price_lakhs: float) -> str:
    """Formats price in ₹ Lakhs or ₹ Crores."""
    if price_lakhs >= 100:
        crores = price_lakhs / 100.0
        return f"₹{crores:.2f} Crores"
    else:
        return f"₹{price_lakhs:.2f} Lakhs"


def predict_house_price(property_data: Union[Dict[str, Any], pd.DataFrame]) -> Dict[str, Any]:
    """Generates price valuation for input residential property."""
    model, metrics, _ = load_housing_model_assets()
    
    if isinstance(property_data, dict):
        # Infer city if missing from Location string
        data = property_data.copy()
        if "City" not in data and "Location" in data:
            data["City"] = data["Location"].split(" - ")[0]
        df = pd.DataFrame([data])
    else:
        df = property_data.copy()
        if "City" not in df.columns and "Location" in df.columns:
            df["City"] = df["Location"].apply(lambda x: str(x).split(" - ")[0])
            
    pred_price = float(model.predict(df)[0])
    pred_price = max(10.0, pred_price)  # Floor price
    
    area = float(df["Area_sqft"].iloc[0])
    price_per_sqft = (pred_price * 100000.0) / area if area > 0 else 0
    
    # Range (+/- 5%)
    low_estimate = pred_price * 0.95
    high_estimate = pred_price * 1.05
    
    return {
        "predicted_price_lakhs": round(pred_price, 2),
        "formatted_price": format_currency_inr(pred_price),
        "low_estimate_lakhs": round(low_estimate, 2),
        "high_estimate_lakhs": round(high_estimate, 2),
        "price_range_formatted": f"{format_currency_inr(low_estimate)} — {format_currency_inr(high_estimate)}",
        "price_per_sqft": round(price_per_sqft, 2),
        "formatted_sqft_rate": f"₹{int(price_per_sqft):,}/sq.ft"
    }


if __name__ == "__main__":
    sample_property = {
        "Location": "Chennai - Anna Nagar",
        "Area_sqft": 1500,
        "Bedrooms": 3,
        "Bathrooms": 2,
        "Age_years": 8,
        "Furnishing": "Semi-Furnished",
        "Parking_spaces": 1,
        "Floor_level": 4,
        "Total_Floors": 12
    }
    try:
        res = predict_house_price(sample_property)
        print("Sample Valuation Result:")
        print(json.dumps(res, indent=2))
    except Exception as e:
        print(f"Prediction note: {e}")
