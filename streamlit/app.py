
import streamlit as st
import pandas as pd
import joblib
import xgboost as xgb

# Load Model Components
preprocessor = joblib.load("car_price_model/preprocessor.pkl")

model = xgb.XGBRegressor()
model.load_model("car_price_model/xgboost_model.json")

# Page Configuration
st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="centered"
)

st.title("🚗 Used Car Price Prediction")
st.write("Enter car information to predict its price.")

# Input Features
st.header("Car Information")

col1, col2 = st.columns(2)

with col1:
    manufacturer = st.selectbox(
        "Manufacturer",
        ['acura', 'alfa-romeo', 'aston-martin', 'audi', 'bmw',
         'buick', 'cadillac', 'chevrolet', 'chrysler', 'datsun',
         'dodge', 'ferrari', 'fiat', 'ford', 'gmc',
         'harley-davidson', 'honda', 'hyundai', 'infiniti',
         'jaguar', 'jeep', 'kia', 'land rover', 'lexus',
         'lincoln', 'mazda', 'mercedes-benz', 'mercury',
         'mini', 'mitsubishi', 'morgan', 'nissan', 'pontiac',
         'porsche', 'ram', 'rover', 'saturn', 'subaru',
         'tesla', 'toyota', 'unknown', 'volkswagen', 'volvo']
    )

    condition = st.selectbox(
        "Condition",
        ['excellent', 'fair', 'good', 'like new', 'new',
         'salvage', 'unknown']
    )

    cylinders = st.selectbox(
        "Cylinders",
        [3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0]
    )

    fuel = st.selectbox(
        "Fuel",
        ['diesel', 'electric', 'gas', 'hybrid', 'other', 'unknown']
    )

    odometer = st.number_input(
        "Odometer (Miles)",
        min_value=0,
        value=50000
    )

    title_status = st.selectbox(
        "Title Status",
        ['clean', 'lien', 'missing', 'parts only',
         'rebuilt', 'salvage', 'unknown']
    )

with col2:
    transmission = st.selectbox(
        "Transmission",
        ['automatic', 'manual', 'other', 'unknown']
    )

    drive = st.selectbox(
        "Drive",
        ['4wd', 'fwd', 'rwd', 'unknown']
    )

    car_type = st.selectbox(
        "Car Type",
        ['bus', 'convertible', 'coupe', 'hatchback',
         'mini-van', 'offroad', 'other', 'pickup',
         'sedan', 'suv', 'truck', 'unknown', 'van', 'wagon']
    )

    paint_color = st.selectbox(
        "Paint Color",
        ['black', 'blue', 'brown', 'custom', 'green',
         'grey', 'orange', 'purple', 'red', 'silver',
         'unknown', 'white', 'yellow']
    )

    state = st.selectbox(
        "State",
        ['ak', 'al', 'ar', 'az', 'ca', 'co', 'ct', 'dc',
         'de', 'fl', 'ga', 'hi', 'ia', 'id', 'il', 'in',
         'ks', 'ky', 'la', 'ma', 'md', 'me', 'mi', 'mn',
         'mo', 'ms', 'mt', 'nc', 'nd', 'ne', 'nh', 'nj',
         'nm', 'nv', 'ny', 'oh', 'ok', 'or', 'pa', 'ri',
         'sc', 'sd', 'tn', 'tx', 'ut', 'va', 'vt', 'wa',
         'wi', 'wv', 'wy']
    )

    car_age = st.number_input(
        "Car Age (Years)",
        min_value=0,
        value=5
    )

# Prediction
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
        "Estimated Car Price",
        f"${prediction:,.2f}"
    )
