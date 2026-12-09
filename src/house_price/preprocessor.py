"""Feature engineering and preprocessing pipeline for House Price Prediction."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler


class HousingFeatureEngineer(BaseEstimator, TransformerMixin):
    """Domain-specific feature engineering for residential real estate."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()

        # 1. Total rooms and average room size
        df["Total_Rooms"] = df["Bedrooms"] + df["Bathrooms"]
        df["Avg_Room_Size"] = np.where(df["Total_Rooms"] > 0, df["Area_sqft"] / df["Total_Rooms"], df["Area_sqft"])

        # 2. Bed to Bath Ratio
        df["Bed_to_Bath_Ratio"] = df["Bedrooms"] / (df["Bathrooms"] + 0.1)

        # 3. New Construction flag (0 or 1 year old)
        df["Is_New_Construction"] = (df["Age_years"] <= 1).astype(int)

        # 4. High-rise flag & relative floor elevation
        df["Is_High_Rise"] = (df["Total_Floors"] >= 10).astype(int)
        df["Floor_Ratio"] = df["Floor_level"] / (df["Total_Floors"] + 0.1)

        return df


def get_housing_preprocessor_pipeline() -> Pipeline:
    """Builds a scikit-learn preprocessing ColumnTransformer pipeline."""
    numeric_features = [
        "Area_sqft",
        "Bedrooms",
        "Bathrooms",
        "Age_years",
        "Parking_spaces",
        "Floor_level",
        "Total_Floors",
        "Total_Rooms",
        "Avg_Room_Size",
        "Bed_to_Bath_Ratio",
        "Is_New_Construction",
        "Is_High_Rise",
        "Floor_Ratio",
    ]

    categorical_features = ["Location", "City", "Furnishing"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", RobustScaler(), numeric_features),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), categorical_features),
        ],
        remainder="drop",
    )

    full_pipeline = Pipeline(steps=[("feature_engineering", HousingFeatureEngineer()), ("preprocessor", preprocessor)])

    return full_pipeline


def get_feature_names_out(pipeline: Pipeline, input_df: pd.DataFrame) -> list:
    """Extracts output feature names after preprocessing."""
    fe_df = pipeline.named_steps["feature_engineering"].transform(input_df)
    preprocessor = pipeline.named_steps["preprocessor"]

    if not hasattr(preprocessor, "transformers_"):
        preprocessor.fit(fe_df)

    feature_names = [
        "Area_sqft",
        "Bedrooms",
        "Bathrooms",
        "Age_years",
        "Parking_spaces",
        "Floor_level",
        "Total_Floors",
        "Total_Rooms",
        "Avg_Room_Size",
        "Bed_to_Bath_Ratio",
        "Is_New_Construction",
        "Is_High_Rise",
        "Floor_Ratio",
    ]

    cat_encoder = preprocessor.named_transformers_["cat"]
    cat_names = cat_encoder.get_feature_names_out(["Location", "City", "Furnishing"])
    feature_names.extend(cat_names.tolist())

    return feature_names
