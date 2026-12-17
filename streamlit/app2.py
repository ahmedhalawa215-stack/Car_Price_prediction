
import streamlit as st
import pandas as pd
import joblib
import xgboost as xgb
from pathlib import Path

# Load Model Components
APP_DIR = Path(__file__).resolve().parent
preprocessor = joblib.load(APP_DIR / "Car_price_model" / "preprocessor.pkl")

model = xgb.XGBRegressor()
model.load_model(str(APP_DIR / "Car_price_model" / "xgboost_model.json"))

# Page Configuration
st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="centered"
)

# Header
st.title("🚗 CarPrice AI")
st.subheader("Used Car Price Prediction")
st.write(
    "Estimate the market value of your used car "
    "using Machine Learning."
)

st.divider()

# Vehicle Details
st.header("🚘 Vehicle Details")

col1, col2 = st.columns(2)

with col1:

    manufacturer = st.selectbox(
        "Manufacturer",
        [
            'acura', 'alfa-romeo', 'aston-martin', 'audi',
            'bmw', 'buick', 'cadillac', 'chevrolet',
            'chrysler', 'datsun', 'dodge', 'ferrari',
            'fiat', 'ford', 'gmc', 'harley-davidson',
            'honda', 'hyundai', 'infiniti', 'jaguar',
            'jeep', 'kia', 'land rover', 'lexus',
            'lincoln', 'mazda', 'mercedes-benz',
            'mercury', 'mini', 'mitsubishi', 'morgan',
            'nissan', 'pontiac', 'porsche', 'ram',
            'rover', 'saturn', 'subaru', 'tesla',
            'toyota', 'unknown', 'volkswagen', 'volvo'
        ]
    )

    car_type = st.selectbox(
        "Car Type",
        [
            'bus', 'convertible', 'coupe', 'hatchback',
            'mini-van', 'offroad', 'other', 'pickup',
            'sedan', 'suv', 'truck', 'unknown',
            'van', 'wagon'
        ]
    )

    condition = st.selectbox(
        "Condition",
        [
            'excellent', 'fair', 'good',
            'like new', 'new', 'salvage', 'unknown'
        ]
    )

    car_age = st.number_input(
        "Car Age (Years)",
        min_value=0,
        value=5
    )

with col2:

    odometer = st.number_input(
        "Odometer (Miles)",
        min_value=0,
        value=50000
    )

    cylinders = st.selectbox(
        "Cylinders",
        [3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0]
    )

    fuel = st.selectbox(
        "Fuel Type",
        ['diesel', 'electric', 'gas', 'hybrid', 'other', 'unknown']
    )

    transmission = st.selectbox(
        "Transmission",
        ['automatic', 'manual', 'other', 'unknown']
    )

st.divider()

# Additional Specifications
st.header("⚙️ Additional Specifications")

col1, col2 = st.columns(2)

with col1:

    drive = st.selectbox(
        "Drive Type",
        ['4wd', 'fwd', 'rwd', 'unknown']
    )

    paint_color = st.selectbox(
        "Paint Color",
        [
            'black', 'blue', 'brown', 'custom', 'green',
            'grey', 'orange', 'purple', 'red', 'silver',
            'unknown', 'white', 'yellow'
        ]
    )

with col2:

    title_status = st.selectbox(
        "Title Status",
        [
            'clean', 'lien', 'missing', 'parts only',
            'rebuilt', 'salvage', 'unknown'
        ]
    )

    state = st.selectbox(
        "State",
        [
            'ak', 'al', 'ar', 'az', 'ca', 'co', 'ct',
            'dc', 'de', 'fl', 'ga', 'hi', 'ia', 'id',
            'il', 'in', 'ks', 'ky', 'la', 'ma', 'md',
            'me', 'mi', 'mn', 'mo', 'ms', 'mt', 'nc',
            'nd', 'ne', 'nh', 'nj', 'nm', 'nv', 'ny',
            'oh', 'ok', 'or', 'pa', 'ri', 'sc', 'sd',
            'tn', 'tx', 'ut', 'va', 'vt', 'wa', 'wi',
            'wv', 'wy'
        ]
    )

st.divider()

# Prediction
st.header("💰 Price Estimation")

if st.button("Predict Car Price", use_container_width=True):

    input_data = pd.DataFrame([{
        'manufacturer': manufacturer,
        'condition': condition,
        'cylinders': cylinders,
        'fuel': fuel,
        'odometer': odometer,
        'title_status': title_status,
        'transmission': transmission,
        'drive': drive,
        'type': car_type,
        'paint_color': paint_color,
        'state': state,
        'car_age': car_age
    }])

    transformed_data = preprocessor.transform(input_data)

    prediction = model.predict(transformed_data)[0]

    st.success("Prediction Completed!")

    st.metric(
        label="Estimated Car Price",
        value=f"${prediction:,.2f}"
    )

    st.caption(
        "This is an estimated price based on the trained "
        "XGBoost model, not a guaranteed market price."
    )
    