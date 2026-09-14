# 🏡 Project 2: Advanced Real Estate Property Valuation Engine

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4%2B-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-red.svg)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B.svg)](https://streamlit.io/)
[![Status](https://img.shields.io/badge/Status-Completed-success.svg)](https://github.com/Dheeraj23qw/house-price-prediction)

> An Automated Valuation Model (AVM) for residential real estate pricing across major Indian metropolitan cities. Incorporates hedonic feature engineering, RobustScaler data normalization, multi-model benchmarking, and a production Streamlit valuation interface.

📑 **[Technical Architecture & System Specification](./docs/ARCHITECTURE.md)**: Deep dive into hedonic pricing theory, regularization mathematics, robust scaling, and engineering tradeoffs.

---

## 📌 1. Problem Overview & Objectives

Accurate property valuation is fundamental for home buyers, sellers, real estate developers, and mortgage underwriters. Market pricing is heavily influenced by non-linear relationships between location prestige, built-up square footage, room configurations, property age, and floor elevation.

**Objective:**
Build an end-to-end regression engine predicting residential property prices (in ₹ Lakhs / Crores) with high accuracy ($R^2 > 0.95$), low percentage error ($MAPE < 7\%$), and transparent property characteristic breakdowns.

---

## 🧠 2. ML Concepts & Techniques Demonstrated

* **Exploratory Data Analysis & Outlier Handling**: Statistical percentile trimming (1st to 99th quantile) on property area and price distributions.
* **Domain Feature Engineering**:
  * `Total_Rooms`: Aggregate of bedrooms and bathrooms.
  * `Avg_Room_Size`: Built-up area per room (`Area_sqft / Total_Rooms`).
  * `Bed_to_Bath_Ratio`: Configuration proportion indicator.
  * `Is_New_Construction`: Binary flag for properties $\le 1$ year old.
  * `Is_High_Rise` & `Floor_Ratio`: Elevation premium modeling in multi-story towers.
* **Leakage-Free Transformation Pipeline**: Encapsulated `ColumnTransformer` with `StandardScaler` for numerical attributes and `OneHotEncoder` for locations/furnishing.
* **5-Fold Cross-Validation Benchmark**: Comprehensive evaluation comparing **Ridge Regression**, **Random Forest Regressor**, and **XGBoost Regressor**.
* **Hyperparameter Optimization**: `GridSearchCV` on XGBoost parameters (depth, learning rate, tree count, subsampling).
* **Evaluation Metrics**: $R^2$ Variance Explained, Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and Mean Absolute Percentage Error (MAPE).
* **Interactive Streamlit Web Dashboard**: Real-time property valuation calculator with instant presets, fair price ranges, and batch CSV valuation mode.

---

## 🏗️ 3. Architecture & Data Flow

```mermaid
flowchart LR
    A[Raw Real Estate Data] --> B[Outlier Trimming & Cleaning]
    B --> C[Feature Engineering: Total Rooms, Floor Ratio, Size Ratios]
    C --> D[ColumnTransformer Pipeline]
    D --> E[5-Fold CV Benchmark: Ridge vs RF vs XGBoost]
    E --> F[XGBoost Hyperparameter Tuning]
    F --> G[Serialized Pipeline: house_price_pipeline.joblib]
    G --> H[Streamlit Property Valuation UI]
```

---

## 📊 4. Model Evaluation & Benchmark Results

5-Fold Cross-Validation on Training Split (4,625 properties):

| Model | $R^2$ Score | MAE (₹ Lakhs) | RMSE (₹ Lakhs) |
| :--- | :---: | :---: | :---: |
| **Ridge Regression** | 0.9093 | ₹16.80L | ₹27.86L |
| **Random Forest Regressor** | 0.9728 | ₹10.27L | ₹15.29L |
| **XGBoost Regressor (Tuned)** 🏆 | **0.9799** | **₹8.42L** | **₹13.14L** |

### Test Set Performance (1,153 held-out listings):
* **$R^2$ Score**: `0.9799` (explains **98.0%** of property price variance)
* **Mean Absolute Error (MAE)**: `₹7.95 Lakhs`
* **Mean Absolute Percentage Error (MAPE)**: `5.93%`
* **Root Mean Squared Error (RMSE)**: `₹12.99 Lakhs`

---

## 🖥️ 5. Streamlit Dashboard Features

1. **💰 Real-Time Valuation Calculator**:
   - Sliders and select boxes for location, built-up area, BHK configuration, property age, furnishing, and floor levels.
   - Quick 1-Click Presets (*Chennai 3 BHK*, *Mumbai Bandra Luxury*, *Bengaluru Tech Corridor*, etc.).
   - Estimated Fair Valuation Card with fair value bands (e.g. `₹1.82 Crores (Fair Value Band: ₹1.73 — ₹1.91 Crores)`).
   - Price per sq.ft metric and property layout breakdown.
2. **📊 Model Benchmarks & Predictive Drivers**:
   - Cross-validation leaderboard and test metrics.
   - Plotly horizontal bar chart of top feature importances.
3. **📁 Batch Property Portfolio Valuation**:
   - Upload CSV files of real estate inventory to compute bulk valuations with downloadable output.

---

## 🚀 6. How to Run Locally

```bash
cd 02-house-price-prediction
pip install -r requirements.txt
python src/train.py
streamlit run app.py
```

---

## 📂 7. Project Structure

```text
02-house-price-prediction/
├── data/
│   ├── raw/                      # Raw housing dataset
│   └── processed/                # Cleaned property dataset
├── notebooks/
│   ├── 01_eda_and_preprocessing.ipynb
│   └── 02_model_experimentation.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py            # Dataset generation & outlier cleaning
│   ├── preprocessor.py           # Feature engineering & ColumnTransformer
│   ├── train.py                  # CV benchmarking & hyperparameter tuning
│   └── predict.py                # Valuation inference engine
├── models/
│   ├── house_price_pipeline.joblib
│   ├── model_metrics.json
│   └── feature_importances.json
├── app.py                        # Streamlit web application
├── requirements.txt
└── README.md
```
