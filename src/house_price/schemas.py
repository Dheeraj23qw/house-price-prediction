"""Input contract for one property. City is not an input: it is derived from Location."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .data_loader import LOCATIONS

LocationName = Literal[tuple(LOCATIONS)]  # type: ignore[valid-type]

# Columns the model receives, in order (City is derived).
INPUT_COLUMNS = [
    "Location", "Area_sqft", "Bedrooms", "Bathrooms", "Age_years",
    "Furnishing", "Parking_spaces", "Floor_level", "Total_Floors",
]  # fmt: skip
FEATURE_COLUMNS = ["Location", "City", *INPUT_COLUMNS[1:]]

# Numeric inputs whose training range is recorded, to flag extrapolation.
RANGE_CHECKED = ["Area_sqft", "Bedrooms", "Bathrooms", "Age_years", "Parking_spaces", "Floor_level", "Total_Floors"]


class Property(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Location: LocationName
    Area_sqft: float = Field(gt=100, le=20_000, description="Carpet/built-up area in square feet")
    Bedrooms: int = Field(ge=1, le=10)
    Bathrooms: int = Field(ge=1, le=10)
    Age_years: int = Field(ge=0, le=100)
    Furnishing: Literal["Unfurnished", "Semi-Furnished", "Fully-Furnished"]
    Parking_spaces: int = Field(ge=0, le=10)
    Floor_level: int = Field(ge=0, le=150, description="0 = ground floor")
    Total_Floors: int = Field(ge=1, le=150)

    @model_validator(mode="after")
    def _floor_within_building(self):
        if self.Floor_level > self.Total_Floors:
            raise ValueError("Floor_level cannot exceed Total_Floors")
        return self


def city_of(location: str) -> str:
    return LOCATIONS[location]["city"]
