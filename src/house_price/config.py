"""Filesystem locations and limits, overridable through environment variables for container deployments."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = Path(os.environ.get("HOUSE_MODELS_DIR", PROJECT_ROOT / "models"))
DATA_DIR = Path(os.environ.get("HOUSE_DATA_DIR", PROJECT_ROOT / "data"))

MODEL_PATH = MODELS_DIR / "house_price_pipeline.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
FEATURE_IMPORTANCE_PATH = MODELS_DIR / "feature_importances.json"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

RAW_DATA_PATH = DATA_DIR / "raw" / "house_prices.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed" / "cleaned_house_prices.csv"

# Nominal coverage of the valuation interval, calibrated out-of-fold at training time.
INTERVAL_COVERAGE = 0.90

MAX_BATCH_ROWS = int(os.environ.get("HOUSE_MAX_BATCH_ROWS", "1000"))
