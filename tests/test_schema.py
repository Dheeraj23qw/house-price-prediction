import pytest

from house_price.predict import InvalidPropertyError, validate_property


def test_valid_property_gets_city(prop):
    assert validate_property(prop)["City"] == "Chennai"


@pytest.mark.parametrize("field,value", [
    ("Area_sqft", 0), ("Bedrooms", 0), ("Age_years", -1), ("Location", "Atlantis - Downtown"), ("Furnishing", "Luxury"),
])  # fmt: skip
def test_out_of_domain_rejected(prop, field, value):
    with pytest.raises(InvalidPropertyError):
        validate_property({**prop, field: value})


def test_floor_above_building_rejected(prop):
    with pytest.raises(InvalidPropertyError):
        validate_property({**prop, "Floor_level": 20, "Total_Floors": 12})


def test_city_is_not_an_input(prop):
    # City is derived; a caller cannot send one that contradicts Location.
    with pytest.raises(InvalidPropertyError):
        validate_property({**prop, "City": "Mumbai"})
