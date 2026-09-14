"""Data generator, loader, and initial cleaning for House Price Prediction dataset."""

import os
import numpy as np
import pandas as pd
from typing import Tuple, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "house_prices.csv")
PROCESSED_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "cleaned_house_prices.csv")

LOCATIONS = {
    "Chennai - OMR": {"base_rate": 5500, "city": "Chennai"},
    "Chennai - Anna Nagar": {"base_rate": 11500, "city": "Chennai"},
    "Chennai - Velachery": {"base_rate": 7200, "city": "Chennai"},
    "Bengaluru - Whitefield": {"base_rate": 6800, "city": "Bengaluru"},
    "Bengaluru - Indiranagar": {"base_rate": 13500, "city": "Bengaluru"},
    "Bengaluru - Electronic City": {"base_rate": 5200, "city": "Bengaluru"},
    "Mumbai - Andheri West": {"base_rate": 22000, "city": "Mumbai"},
    "Mumbai - Bandra West": {"base_rate": 38000, "city": "Mumbai"},
    "Mumbai - Navi Mumbai": {"base_rate": 9500, "city": "Mumbai"},
    "Hyderabad - Hitec City": {"base_rate": 8200, "city": "Hyderabad"},
    "Hyderabad - Gachibowli": {"base_rate": 7600, "city": "Hyderabad"},
    "Pune - Wakad": {"base_rate": 6200, "city": "Pune"},
    "Pune - Koregaon Park": {"base_rate": 12000, "city": "Pune"},
    "Delhi NCR - Gurgaon": {"base_rate": 9800, "city": "Delhi NCR"},
    "Delhi NCR - Noida": {"base_rate": 6500, "city": "Delhi NCR"}
}


def generate_housing_data(num_samples: int = 6000, random_state: int = 42) -> pd.DataFrame:
    """Generates a realistic Indian real estate property valuation dataset."""
    np.random.seed(random_state)
    
    loc_names = list(LOCATIONS.keys())
    loc_probs = [0.08, 0.06, 0.07, 0.09, 0.05, 0.08, 0.07, 0.04, 0.08, 0.08, 0.07, 0.07, 0.05, 0.09, 0.06]
    loc_probs = [p / sum(loc_probs) for p in loc_probs]
    
    chosen_locs = np.random.choice(loc_names, size=num_samples, p=loc_probs)
    
    # BHK distribution: 1, 2, 3, 4, 5
    bhk = np.random.choice([1, 2, 3, 4, 5], size=num_samples, p=[0.12, 0.42, 0.32, 0.11, 0.03])
    
    # Area based on BHK with realistic variation
    base_sqft = {1: 550, 2: 980, 3: 1520, 4: 2350, 5: 3400}
    sqft_list = []
    for b in bhk:
        mean_area = base_sqft[b]
        area = int(np.random.normal(loc=mean_area, scale=mean_area * 0.15))
        area = max(380, min(area, 5500))
        sqft_list.append(area)
    sqft = np.array(sqft_list)
    
    # Bathrooms: typically <= BHK + 1, min 1
    bathrooms = []
    for b in bhk:
        if b == 1:
            bath = 1
        elif b == 2:
            bath = np.random.choice([1, 2], p=[0.2, 0.8])
        elif b == 3:
            bath = np.random.choice([2, 3], p=[0.35, 0.65])
        else:
            bath = np.random.choice([b - 1, b, b + 1], p=[0.25, 0.65, 0.10])
        bathrooms.append(int(bath))
    bathrooms = np.array(bathrooms)
    
    # Age of property (0 = new construction, up to 30 years)
    age = np.random.exponential(scale=6.0, size=num_samples).astype(int)
    age = np.clip(age, 0, 30)
    
    # Furnishing
    furnishing = np.random.choice(
        ["Unfurnished", "Semi-Furnished", "Fully-Furnished"],
        size=num_samples,
        p=[0.28, 0.52, 0.20]
    )
    
    # Parking spaces
    parking = np.random.choice([0, 1, 2, 3], size=num_samples, p=[0.22, 0.53, 0.21, 0.04])
    
    # Floors
    total_floors = np.random.choice([4, 8, 12, 18, 25, 30], size=num_samples, p=[0.15, 0.25, 0.25, 0.20, 0.10, 0.05])
    floor_level = [int(np.random.randint(1, tf + 1)) for tf in total_floors]
    floor_level = np.array(floor_level)
    
    # Pricing formula (Price in ₹ Lakhs)
    # Price = (Base Rate * sqft * Age Factor * Furnishing Factor * Floor Premium + Parking Bonus) / 100,000
    prices = []
    for i in range(num_samples):
        loc = chosen_locs[i]
        rate = LOCATIONS[loc]["base_rate"]
        area_val = sqft[i]
        age_val = age[i]
        furn_val = furnishing[i]
        park_val = parking[i]
        flr = floor_level[i]
        
        # Age depreciation: ~0.8% per year up to 25% max
        age_factor = 1.0 - min(0.25, age_val * 0.008)
        
        # Furnishing bonus
        furn_multiplier = {"Unfurnished": 1.0, "Semi-Furnished": 1.06, "Fully-Furnished": 1.15}[furn_val]
        
        # Floor level factor (higher floors in high-rises get ~2-5% premium)
        floor_factor = 1.0 + min(0.06, (flr / 30.0) * 0.06)
        
        # Parking addition (Rs 2.5 Lakhs per parking spot)
        parking_value = park_val * 250000
        
        # Base valuation in Rupees
        raw_price_rs = (rate * area_val * age_factor * furn_multiplier * floor_factor) + parking_value
        
        # Realistic market noise (+/- 6% Gaussian)
        noise = np.random.normal(loc=1.0, scale=0.06)
        final_price_rs = raw_price_rs * noise
        
        # Convert to Lakhs (1 Lakh = 100,000 INR)
        price_lakhs = round(final_price_rs / 100000.0, 2)
        prices.append(price_lakhs)
        
    df = pd.DataFrame({
        "Location": chosen_locs,
        "City": [LOCATIONS[l]["city"] for l in chosen_locs],
        "Area_sqft": sqft,
        "Bedrooms": bhk,
        "Bathrooms": bathrooms,
        "Age_years": age,
        "Furnishing": furnishing,
        "Parking_spaces": parking,
        "Floor_level": floor_level,
        "Total_Floors": total_floors,
        "Price_Lakhs": prices
    })
    
    return df


def load_raw_data(data_path: Optional[str] = None) -> pd.DataFrame:
    """Loads raw dataset from disk or generates if missing."""
    file_path = data_path or RAW_DATA_PATH
    if not os.path.exists(file_path):
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        print(f"Generating realistic housing dataset to {file_path}...")
        df = generate_housing_data()
        df.to_csv(file_path, index=False)
        print(f"Generated {len(df)} property records.")
    else:
        df = pd.read_csv(file_path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Cleans data, removes statistical outliers via Percentile Trimming (1st/99th percentile) on Area and Price."""
    df_clean = df.copy()
    
    # Handle missing values if any
    df_clean["Area_sqft"] = pd.to_numeric(df_clean["Area_sqft"], errors="coerce").fillna(df_clean["Area_sqft"].median())
    if "Price_Lakhs" in df_clean.columns:
        df_clean["Price_Lakhs"] = pd.to_numeric(df_clean["Price_Lakhs"], errors="coerce").fillna(df_clean["Price_Lakhs"].median())
    
    # Outlier removal via percentile trimming on Area and Price
    p01_area = df_clean["Area_sqft"].quantile(0.01)
    p99_area = df_clean["Area_sqft"].quantile(0.99)
    df_clean = df_clean[
        (df_clean["Area_sqft"] >= p01_area) & (df_clean["Area_sqft"] <= p99_area)
    ].reset_index(drop=True)
    
    if "Price_Lakhs" in df_clean.columns:
        p01_price = df_clean["Price_Lakhs"].quantile(0.01)
        p99_price = df_clean["Price_Lakhs"].quantile(0.99)
        df_clean = df_clean[
            (df_clean["Price_Lakhs"] >= p01_price) & (df_clean["Price_Lakhs"] <= p99_price)
        ].reset_index(drop=True)
    
    return df_clean


def get_feature_target_split(df: pd.DataFrame, target_col: str = "Price_Lakhs") -> Tuple[pd.DataFrame, pd.Series]:
    """Splits into feature matrix X and target y."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


if __name__ == "__main__":
    df_raw = load_raw_data()
    print(f"Raw shape: {df_raw.shape}")
    df_clean = clean_data(df_raw)
    print(f"Cleaned shape: {df_clean.shape}")
    os.makedirs(os.path.dirname(PROCESSED_DATA_PATH), exist_ok=True)
    df_clean.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"Saved processed dataset to {PROCESSED_DATA_PATH}")
