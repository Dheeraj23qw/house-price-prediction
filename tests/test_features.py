import pandas as pd

from house_price.data_loader import LOCATIONS, clean_data, generate_housing_data
from house_price.preprocessor import HousingFeatureEngineer
from house_price.schemas import city_of


def test_engineered_features(prop):
    df = HousingFeatureEngineer().transform(pd.DataFrame([{**prop, "City": "Chennai"}]))
    row = df.iloc[0]
    assert row["Total_Rooms"] == 5
    assert row["Avg_Room_Size"] == 300
    assert row["Is_New_Construction"] == 0
    assert row["Is_High_Rise"] == 1


def test_city_derived_from_location():
    for loc, info in LOCATIONS.items():
        assert city_of(loc) == info["city"] == loc.split(" - ")[0]


def test_generator_is_deterministic():
    pd.testing.assert_frame_equal(generate_housing_data(200, 1), generate_housing_data(200, 1))


def test_clean_data_trims_extremes():
    df = generate_housing_data(1000, 3)
    out = clean_data(df)
    assert len(out) < len(df)
    assert out["Price_Lakhs"].max() <= df["Price_Lakhs"].quantile(0.99)
