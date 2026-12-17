
from pathlib import Path

import joblib
import pandas as pd
import xgboost as xgb


# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "Car_price_model"

PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.pkl"
MODEL_PATH = MODEL_DIR / "xgboost_model.json"


# Reference information
REFERENCE_YEAR = 2026
MIN_PRICE = 500


# Load Preprocessor
preprocessor = joblib.load(PREPROCESSOR_PATH)


# Load XGBoost Model
model = xgb.XGBRegressor()
model.load_model(str(MODEL_PATH))


# Metadata
def load_metadata():

    categories = {
        "manufacturer": [
            "acura", "alfa-romeo", "aston-martin", "audi", "bmw",
            "buick", "cadillac", "chevrolet", "chrysler", "datsun",
            "dodge", "ferrari", "fiat", "ford", "gmc",
            "harley-davidson", "honda", "hyundai", "infiniti",
            "jaguar", "jeep", "kia", "land rover", "lexus",
            "lincoln", "mazda", "mercedes-benz", "mercury", "mini",
            "mitsubishi", "morgan", "nissan", "pontiac", "porsche",
            "ram", "rover", "saturn", "subaru", "tesla",
            "toyota", "unknown", "volkswagen", "volvo"
        ],

        "type": [
            "bus", "convertible", "coupe", "hatchback", "mini-van",
            "offroad", "other", "pickup", "sedan", "suv",
            "truck", "unknown", "van", "wagon"
        ],

        "condition": [
            "excellent", "fair", "good", "like new",
            "new", "salvage", "unknown"
        ],

        "fuel": [
            "diesel", "electric", "gas", "hybrid", "other", "unknown"
        ],

        "transmission": [
            "automatic", "manual", "other", "unknown"
        ],

        "drive": [
            "4wd", "fwd", "rwd", "unknown"
        ],

        "title_status": [
            "clean", "lien", "missing", "parts only",
            "rebuilt", "salvage", "unknown"
        ],

        "paint_color": [
            "black", "blue", "brown", "custom", "green",
            "grey", "orange", "purple", "red", "silver",
            "unknown", "white", "yellow"
        ],

        "state": [
            "ak", "al", "ar", "az", "ca", "co", "ct", "dc",
            "de", "fl", "ga", "hi", "ia", "id", "il", "in",
            "ks", "ky", "la", "ma", "md", "me", "mi", "mn",
            "mo", "ms", "mt", "nc", "nd", "ne", "nh", "nj",
            "nm", "nv", "ny", "oh", "ok", "or", "pa", "ri",
            "sc", "sd", "tn", "tx", "ut", "va", "vt", "wa",
            "wi", "wv", "wy"
        ]
    }

    return {
        "categories": categories,
        "cylinders": [3, 4, 5, 6, 8, 10, 12],
        "reference_year": REFERENCE_YEAR,
        "min_price": MIN_PRICE
    }


# Prediction
def inference(payload):

    # Convert year to car_age
    car_age = REFERENCE_YEAR - int(payload["year"])

    # Calculate miles_per_year
    miles_per_year = (
        float(payload["odometer"]) / max(car_age, 1)
    )

    # Prepare all 13 input features
    input_data = pd.DataFrame([{
        "manufacturer": payload["manufacturer"],
        "condition": payload["condition"],
        "cylinders": float(payload["cylinders"]),
        "fuel": payload["fuel"],
        "odometer": float(payload["odometer"]),
        "title_status": payload["title_status"],
        "transmission": payload["transmission"],
        "drive": payload["drive"],
        "type": payload["type"],
        "paint_color": payload["paint_color"],
        "state": payload["state"],
        "car_age": car_age,
        "miles_per_year": miles_per_year
    }])

    # Apply preprocessing
    transformed_data = preprocessor.transform(input_data)

    # Predict car price
    prediction = model.predict(transformed_data)[0]

    return float(prediction)
