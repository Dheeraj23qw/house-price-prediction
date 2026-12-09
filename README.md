# 🏡 Advanced Real Estate Property Valuation Engine

[![CI](https://github.com/Dheeraj23qw/house-price-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/Dheeraj23qw/house-price-prediction/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.4-red.svg)](https://xgboost.readthedocs.io/)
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
   - Valuation card with a calibrated 90 % interval (e.g. `₹1.82 Crores, 90 % interval ₹1.60 — ₹2.03 Crores`) and a warning when inputs fall outside the training data.
   - Price per sq.ft metric and property layout breakdown.
2. **📊 Model Benchmarks & Predictive Drivers**:
   - Cross-validation leaderboard and test metrics.
   - Plotly horizontal bar chart of top feature importances.
3. **📁 Batch Property Portfolio Valuation**:
   - Upload CSV files of real estate inventory; every row is validated (a bad row is reported by index) and valued with its interval and an extrapolation flag.

---

## 🚀 6. How to Run

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dashboard,dev]"
```

| Task | Command |
|:--|:--|
| Train (CV benchmark, tuning, interval calibration, artifacts) | `python -m house_price.train` |
| Value a sample property | `python -m house_price.predict` |
| HTTP API | `uvicorn house_price.api:app --port 8000` → docs at `/docs` |
| Dashboard | `streamlit run app.py` |
| Tests and lint | `pytest` · `ruff check src tests app.py` |
| Container | `docker build -t house-price . && docker run -p 8000:8000 house-price` |

### API

| Method | Path | Purpose |
|:--|:--|:--|
| `GET` | `/health` | Liveness |
| `GET` | `/v1/model` | Model version, test metrics, interval calibration, training ranges |
| `POST` | `/v1/valuate` | Value one property: price, 90 % interval, ₹/sq.ft, extrapolation warnings |
| `POST` | `/v1/valuate/batch` | Value up to 1,000 properties |

```bash
curl -s localhost:8000/v1/valuate -H 'content-type: application/json' -d '{
  "property": {"Location": "Chennai - Anna Nagar", "Area_sqft": 1500, "Bedrooms": 3, "Bathrooms": 2,
    "Age_years": 8, "Furnishing": "Semi-Furnished", "Parking_spaces": 1, "Floor_level": 4, "Total_Floors": 12}}'
```

`City` is not an input: it is derived from `Location`, so the two can never contradict each other.

---

## 🛠️ 7. Production Engineering

* **Honest uncertainty** — the old fixed "±5 % fair value band" contained only **51 %** of real held-out prices. The interval is now calibrated from out-of-fold residuals on the training split (≈ −12 % / +12 %) and covers **89 %** of held-out prices against a nominal 90 %; CI fails if coverage drifts more than 5 points.
* **Extrapolation warnings** — training ranges are stored with the model; an input outside them (a 15,000 sq.ft flat, an 80-floor tower) is still valued but flagged.
* **No silent clamping** — the old code floored every estimate at ₹10 Lakhs; out-of-domain input is now rejected or flagged instead.
* **Strict input contract** — Pydantic schema: known locations and furnishing types, numeric ranges, floor ≤ total floors, unknown fields rejected.
* **Traceable artifacts** — `models/model_metadata.json` records artifact and training-data SHA-256, library versions and test metrics; a test fails if the artifact and metadata drift apart.
* **Quality gate** — CI fails below test R² 0.95 or above 8 % MAPE.
* **Installable package** — the pickle references `house_price.*`, so it loads wherever the package is installed (no `sys.path` hacks).
* **Container** — slim, non-root, health-checked; CI builds it and smoke-tests a real request.
* **CI** — ruff, formatting and 30 tests on Python 3.12–3.13, plus the Docker build.

---

## 📂 8. Project Structure

```text
house-price-prediction/
├── src/house_price/
│   ├── config.py           # Paths (env-overridable), interval coverage, batch limit
│   ├── schemas.py          # Property input contract, derived City
│   ├── data_loader.py      # Synthetic market generator, outlier trimming
│   ├── preprocessor.py     # HousingFeatureEngineer & ColumnTransformer
│   ├── train.py            # CV benchmark, tuning, interval calibration, artifacts + metadata
│   ├── predict.py          # Validation, valuation, interval, extrapolation warnings
│   └── api.py              # FastAPI service
├── tests/                  # Features, schema, inference, API, model quality
├── models/                 # Pipeline, metrics, feature importances, metadata
├── notebooks/              # EDA and experimentation
├── app.py                  # Streamlit dashboard
├── Dockerfile
├── pyproject.toml
└── .github/workflows/ci.yml
```
