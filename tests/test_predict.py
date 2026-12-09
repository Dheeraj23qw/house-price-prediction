import pandas as pd
import pytest

from house_price import config
from house_price.predict import InvalidPropertyError, format_currency_inr, predict_batch, predict_house_price
from tests.conftest import requires_model


def test_currency_format():
    assert format_currency_inr(45.5) == "₹45.50 Lakhs"
    assert format_currency_inr(250) == "₹2.50 Crores"


@requires_model
def test_valuation_has_calibrated_band(prop):
    r = predict_house_price(prop)
    assert r["low_estimate_lakhs"] < r["predicted_price_lakhs"] < r["high_estimate_lakhs"]
    assert r["interval_coverage"] == pytest.approx(0.9)
    assert r["warnings"] == []


@requires_model
def test_premium_location_and_size_increase_price(prop):
    base = predict_house_price(prop)["predicted_price_lakhs"]
    assert predict_house_price({**prop, "Location": "Mumbai - Bandra West"})["predicted_price_lakhs"] > base
    assert predict_house_price({**prop, "Area_sqft": 2500, "Bedrooms": 4, "Bathrooms": 4})["predicted_price_lakhs"] > base


@requires_model
def test_extrapolation_is_flagged(prop):
    r = predict_house_price({**prop, "Area_sqft": 15000, "Total_Floors": 80, "Floor_level": 70})
    assert any("Area_sqft" in w for w in r["warnings"])
    assert any("Total_Floors" in w for w in r["warnings"])


@requires_model
def test_batch_values_every_row_and_ignores_city_column(prop):
    df = pd.DataFrame([prop, {**prop, "Location": "Mumbai - Bandra West"}, prop])
    df["City"] = "Wrong"
    out = predict_batch(df)
    assert len(out) == 3
    assert out["Predicted_Price_Lakhs"].iloc[0] == out["Predicted_Price_Lakhs"].iloc[2]
    assert out["Predicted_Price_Lakhs"].iloc[1] > out["Predicted_Price_Lakhs"].iloc[0]
    assert out["Predicted_Price_Lakhs"].iloc[0] == predict_house_price(prop)["predicted_price_lakhs"]


@requires_model
def test_batch_names_bad_row(prop):
    with pytest.raises(InvalidPropertyError, match="row 1"):
        predict_batch(pd.DataFrame([prop, {**prop, "Bedrooms": 0}]))


@requires_model
def test_batch_missing_column(prop):
    with pytest.raises(InvalidPropertyError, match="missing columns"):
        predict_batch(pd.DataFrame([prop]).drop(columns=["Location"]))


@requires_model
def test_batch_limit(prop, monkeypatch):
    monkeypatch.setattr(config, "MAX_BATCH_ROWS", 2)
    with pytest.raises(InvalidPropertyError, match="limit"):
        predict_batch(pd.DataFrame([prop] * 3))
