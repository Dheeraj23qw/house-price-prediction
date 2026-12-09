"""Model training, evaluation, and serialization pipeline for House Price Prediction."""

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from .config import FEATURE_IMPORTANCE_PATH, INTERVAL_COVERAGE, METRICS_PATH, MODEL_METADATA_PATH, MODEL_PATH, MODELS_DIR, RAW_DATA_PATH
from .data_loader import clean_data, get_feature_target_split, load_raw_data, sha256_file
from .preprocessor import get_feature_names_out, get_housing_preprocessor_pipeline
from .schemas import FEATURE_COLUMNS, RANGE_CHECKED

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def build_candidate_regressors() -> dict[str, Pipeline]:
    """Instantiates candidate regression models wrapped with preprocessing pipeline."""
    preprocessor = get_housing_preprocessor_pipeline()

    candidates = {
        "Ridge Regression": Pipeline([("preprocessor", preprocessor), ("regressor", Ridge(alpha=1.0, random_state=42))]),
        "Random Forest Regressor": Pipeline(
            [
                ("preprocessor", preprocessor),
                ("regressor", RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_split=4, random_state=42)),
            ]
        ),
        "XGBoost Regressor": Pipeline(
            [
                ("preprocessor", preprocessor),
                ("regressor", XGBRegressor(n_estimators=150, max_depth=5, learning_rate=0.08, random_state=42, n_jobs=1)),
            ]
        ),
    }
    return candidates


def evaluate_cross_validation(candidates: dict[str, Pipeline], X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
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
            "RMSE (Lakhs)": float(-np.mean(scores["test_neg_root_mean_squared_error"])),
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
    pipeline = Pipeline([("preprocessor", preprocessor), ("regressor", XGBRegressor(random_state=42, n_jobs=1))])

    param_grid = {
        "regressor__n_estimators": [100, 180],
        "regressor__max_depth": [4, 6],
        "regressor__learning_rate": [0.05, 0.1],
        "regressor__subsample": [0.8, 1.0],
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    grid_search = GridSearchCV(pipeline, param_grid=param_grid, scoring="r2", cv=cv, n_jobs=1, verbose=0)

    grid_search.fit(X_train, y_train)
    print(f"Best CV R²: {grid_search.best_score_:.4f}", flush=True)
    print(f"Best Parameters: {grid_search.best_params_}", flush=True)
    return grid_search.best_estimator_


def extract_feature_importances(pipeline: Pipeline, X_sample: pd.DataFrame) -> dict[str, float]:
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

    feat_dict = dict(zip(feature_names, [float(x) for x in importances], strict=True))
    return dict(sorted(feat_dict.items(), key=lambda item: item[1], reverse=True))


def train_and_save():
    """End-to-end training and serialization workflow."""
    os.makedirs(MODELS_DIR, exist_ok=True)

    # 1. Load Data
    raw_df = load_raw_data()
    cleaned_df = clean_data(raw_df)
    X, y = get_feature_target_split(cleaned_df, target_col="Price_Lakhs")
    X = X[FEATURE_COLUMNS]

    # 2. Train-Test Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    print(f"Dataset Split: Train={len(X_train)} listings, Test={len(X_test)} listings", flush=True)

    # 3. Candidate Benchmark
    candidates = build_candidate_regressors()
    cv_df = evaluate_cross_validation(candidates, X_train, y_train)
    print("\n--- Model Benchmark Summary ---", flush=True)
    print(cv_df.to_string(index=False), flush=True)

    # 4. Hyperparameter Tuning
    best_pipeline = tune_xgboost_regressor(X_train, y_train)

    # 5. Valuation interval: ratio quantiles of out-of-fold predictions on the training split,
    #    so the band reflects real model error instead of a fixed +/-5%.
    oof = cross_val_predict(best_pipeline, X_train, y_train, cv=KFold(n_splits=5, shuffle=True, random_state=7), n_jobs=1)
    ratios = y_train.to_numpy() / oof
    alpha = (1 - INTERVAL_COVERAGE) / 2
    low_ratio, high_ratio = (float(q) for q in np.quantile(ratios, [alpha, 1 - alpha]))

    # 6. Held-out Test Set Evaluation
    y_pred = best_pipeline.predict(X_test)
    test_r2 = float(r2_score(y_test, y_pred))
    test_mae = float(mean_absolute_error(y_test, y_pred))
    test_rmse = float(root_mean_squared_error(y_test, y_pred))
    test_mape = float(mean_absolute_percentage_error(y_test, y_pred))

    metrics = {
        "cv_results": cv_df.to_dict(orient="records"),
        "test_metrics": {"r2_score": test_r2, "mae_lakhs": test_mae, "rmse_lakhs": test_rmse, "mape_pct": test_mape * 100},
        "interval": {
            "nominal_coverage": INTERVAL_COVERAGE,
            "low_ratio": low_ratio,
            "high_ratio": high_ratio,
            # Fraction of held-out prices that fall inside their predicted band.
            "test_coverage": float(np.mean((y_test >= y_pred * low_ratio) & (y_test <= y_pred * high_ratio))),
        },
        # Inputs outside these ranges are extrapolation; the API flags them.
        "training_ranges": {c: [float(X_train[c].min()), float(X_train[c].max())] for c in RANGE_CHECKED},
    }

    print("\n" + "=" * 65, flush=True)
    print("FINAL TEST EVALUATION (Held-out Test Set)", flush=True)
    print("=" * 65, flush=True)
    print(f"R2 Score: {test_r2:.4f} ({test_r2 * 100:.1f}% variance explained)", flush=True)
    print(f"MAE: Rs. {test_mae:.2f} Lakhs", flush=True)
    print(f"RMSE: Rs. {test_rmse:.2f} Lakhs", flush=True)
    print(f"MAPE: {test_mape * 100:.2f}% mean error", flush=True)
    iv = metrics["interval"]
    print(
        f"{INTERVAL_COVERAGE:.0%} interval: x{low_ratio:.3f} .. x{high_ratio:.3f} (held-out coverage {iv['test_coverage']:.1%})", flush=True
    )

    # 7. Feature Importances
    feat_importances = extract_feature_importances(best_pipeline, X_train)
    print("\nTop 10 Feature Importances:", flush=True)
    for feat, imp in list(feat_importances.items())[:10]:
        print(f"  {feat}: {imp:.4f}", flush=True)

    # 8. Save Artifacts
    joblib.dump(best_pipeline, MODEL_PATH)
    print(f"\nSaved trained pipeline to: {MODEL_PATH}", flush=True)

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to: {METRICS_PATH}", flush=True)

    with open(FEATURE_IMPORTANCE_PATH, "w") as f:
        json.dump(feat_importances, f, indent=2)
    print(f"Saved feature importances to: {FEATURE_IMPORTANCE_PATH}", flush=True)
    write_model_metadata(test_r2, test_mape * 100)


def write_model_metadata(test_r2: float, test_mape_pct: float) -> None:
    """Records what produced the artifact, so a deployed model can be traced and reproduced."""
    import platform
    from datetime import UTC, datetime

    import sklearn
    import xgboost

    artifact_hash = sha256_file(MODEL_PATH)
    meta = {
        "model_version": artifact_hash[:12],
        "artifact_sha256": artifact_hash,
        "training_data_sha256": sha256_file(RAW_DATA_PATH),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "test_r2": test_r2,
        "test_mape_pct": test_mape_pct,
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "pandas": pd.__version__,
    }
    with open(MODEL_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved model metadata to: {MODEL_METADATA_PATH} (version {meta['model_version']})", flush=True)


if __name__ == "__main__":
    train_and_save()
