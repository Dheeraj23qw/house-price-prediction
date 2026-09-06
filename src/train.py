"""Model training, evaluation, and serialization pipeline for House Price Prediction."""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any

from sklearn.model_selection import train_test_split, KFold, cross_validate, GridSearchCV
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error, mean_absolute_percentage_error

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import load_raw_data, clean_data, get_feature_target_split
from preprocessor import get_housing_preprocessor_pipeline, get_feature_names_out

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "house_price_pipeline.joblib")
METRICS_PATH = os.path.join(MODELS_DIR, "model_metrics.json")
FEATURE_IMPORTANCE_PATH = os.path.join(MODELS_DIR, "feature_importances.json")


def build_candidate_regressors() -> Dict[str, Pipeline]:
    """Instantiates candidate regression models wrapped with preprocessing pipeline."""
    preprocessor = get_housing_preprocessor_pipeline()
    
    candidates = {
        "Ridge Regression": Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", Ridge(alpha=1.0, random_state=42))
        ]),
        "Random Forest Regressor": Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(
                n_estimators=100,
                max_depth=12,
                min_samples_split=4,
                random_state=42
            ))
        ]),
        "XGBoost Regressor": Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", XGBRegressor(
                n_estimators=150,
                max_depth=5,
                learning_rate=0.08,
                random_state=42,
                n_jobs=1
            ))
        ])
    }
    return candidates


def evaluate_cross_validation(candidates: Dict[str, Pipeline], X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """Evaluates candidates using 5-Fold Cross-Validation."""
    print("=" * 65, flush=True)
    print("Running 5-Fold Cross-Validation for Housing Regressors...", flush=True)
    print("=" * 65, flush=True)
    
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["r2", "neg_mean_absolute_error", "neg_root_mean_squared_error"]
    
    results = []
    for name, pipeline in candidates.items():
        print(f"Evaluating {name}...", flush=True)
        scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        res = {
            "Model": name,
            "R2 Score": float(np.mean(scores["test_r2"])),
            "MAE (Lakhs)": float(-np.mean(scores["test_neg_mean_absolute_error"])),
            "RMSE (Lakhs)": float(-np.mean(scores["test_neg_root_mean_squared_error"]))
        }
        results.append(res)
        print(f"  -> R2: {res['R2 Score']:.4f} | MAE: Rs.{res['MAE (Lakhs)']:.2f}L | RMSE: Rs.{res['RMSE (Lakhs)']:.2f}L", flush=True)
        
    return pd.DataFrame(results)


def tune_xgboost_regressor(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Tunes XGBoost Regressor using GridSearchCV."""
    print("\n" + "=" * 65, flush=True)
    print("Hyperparameter Tuning for XGBoost Regressor...", flush=True)
    print("=" * 65, flush=True)
    
    preprocessor = get_housing_preprocessor_pipeline()
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", XGBRegressor(random_state=42, n_jobs=1))
    ])
    
    param_grid = {
        "regressor__n_estimators": [100, 180],
        "regressor__max_depth": [4, 6],
        "regressor__learning_rate": [0.05, 0.1],
        "regressor__subsample": [0.8, 1.0]
    }
    
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    grid_search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        scoring="r2",
        cv=cv,
        n_jobs=1,
        verbose=0
    )
    
    grid_search.fit(X_train, y_train)
    print(f"Best CV R²: {grid_search.best_score_:.4f}", flush=True)
    print(f"Best Parameters: {grid_search.best_params_}", flush=True)
    return grid_search.best_estimator_


def extract_feature_importances(pipeline: Pipeline, X_sample: pd.DataFrame) -> Dict[str, float]:
    """Extracts feature importances from trained tree model."""
    preprocessor = pipeline.named_steps["preprocessor"]
    reg = pipeline.named_steps["regressor"]
    feature_names = get_feature_names_out(preprocessor, X_sample)
    
    if hasattr(reg, "feature_importances_"):
        importances = reg.feature_importances_
    elif hasattr(reg, "coef_"):
        importances = np.abs(reg.coef_)
    else:
        importances = np.zeros(len(feature_names))
        
    feat_dict = dict(zip(feature_names, [float(x) for x in importances]))
    return dict(sorted(feat_dict.items(), key=lambda item: item[1], reverse=True))


def train_and_save():
    """End-to-end training and serialization workflow."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # 1. Load Data
    raw_df = load_raw_data()
    cleaned_df = clean_data(raw_df)
    X, y = get_feature_target_split(cleaned_df, target_col="Price_Lakhs")
    
    # 2. Train-Test Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    print(f"Dataset Split: Train={len(X_train)} listings, Test={len(X_test)} listings", flush=True)
    
    # 3. Candidate Benchmark
    candidates = build_candidate_regressors()
    cv_df = evaluate_cross_validation(candidates, X_train, y_train)
    print("\n--- Model Benchmark Summary ---", flush=True)
    print(cv_df.to_string(index=False), flush=True)
    
    # 4. Hyperparameter Tuning
    best_pipeline = tune_xgboost_regressor(X_train, y_train)
    
    # 5. Held-out Test Set Evaluation
    y_pred = best_pipeline.predict(X_test)
    test_r2 = float(r2_score(y_test, y_pred))
    test_mae = float(mean_absolute_error(y_test, y_pred))
    test_rmse = float(root_mean_squared_error(y_test, y_pred))
    test_mape = float(mean_absolute_percentage_error(y_test, y_pred))
    
    metrics = {
        "cv_results": cv_df.to_dict(orient="records"),
        "test_metrics": {
            "r2_score": test_r2,
            "mae_lakhs": test_mae,
            "rmse_lakhs": test_rmse,
            "mape_pct": test_mape * 100
        }
    }
    
    print("\n" + "=" * 65, flush=True)
    print("FINAL TEST EVALUATION (Held-out Test Set)", flush=True)
    print("=" * 65, flush=True)
    print(f"R2 Score: {test_r2:.4f} ({test_r2*100:.1f}% variance explained)", flush=True)
    print(f"MAE: Rs. {test_mae:.2f} Lakhs", flush=True)
    print(f"RMSE: Rs. {test_rmse:.2f} Lakhs", flush=True)
    print(f"MAPE: {test_mape*100:.2f}% mean error", flush=True)
    
    # 6. Feature Importances
    feat_importances = extract_feature_importances(best_pipeline, X_train)
    print("\nTop 10 Feature Importances:", flush=True)
    for feat, imp in list(feat_importances.items())[:10]:
        print(f"  {feat}: {imp:.4f}", flush=True)
        
    # 7. Save Artifacts
    joblib.dump(best_pipeline, MODEL_PATH)
    print(f"\nSaved trained pipeline to: {MODEL_PATH}", flush=True)
    
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to: {METRICS_PATH}", flush=True)
    
    with open(FEATURE_IMPORTANCE_PATH, "w") as f:
        json.dump(feat_importances, f, indent=2)
    print(f"Saved feature importances to: {FEATURE_IMPORTANCE_PATH}", flush=True)


if __name__ == "__main__":
    train_and_save()
