import pytest

from house_price import config


@pytest.fixture
def prop():
    return {
        "Location": "Chennai - Anna Nagar", "Area_sqft": 1500, "Bedrooms": 3, "Bathrooms": 2, "Age_years": 8,
        "Furnishing": "Semi-Furnished", "Parking_spaces": 1, "Floor_level": 4, "Total_Floors": 12,
    }  # fmt: skip


requires_model = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="trained model not present")
