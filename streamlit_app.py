import datetime

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Car Price Prediction 123 ", page_icon="🚗", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


model = load_model()

FEATURE_COLUMNS = list(model.feature_names_in_)

st.title("🚗 Car Price Prediction")
st.write("Predictive analysis for the resale value of a used car.")

col1, col2 = st.columns(2)

with col1:
    year = st.number_input(
        "Year of purchase",
        min_value=1990,
        max_value=datetime.datetime.now().year,
        value=2018,
        step=1,
    )
    present_price = st.number_input(
        "Showroom price (in lakhs)", min_value=0.0, value=5.5, step=0.1, format="%.2f"
    )
    kms_driven = st.number_input("Kilometers driven", min_value=0, value=20000, step=500)
    owner = st.selectbox("Number of previous owners", options=[0, 1, 3])

with col2:
    fuel_type = st.selectbox("Fuel type", options=["Petrol", "Diesel", "CNG"])
    seller_type = st.selectbox("Are you a Dealer or Individual?", options=["Dealer", "Individual"])
    transmission = st.selectbox("Transmission type", options=["Manual", "Automatic"])

if st.button("Calculate the Selling Price", type="primary"):
    if fuel_type == "Petrol":
        petrol, diesel = 1, 0
    elif fuel_type == "Diesel":
        petrol, diesel = 0, 1
    else:  # CNG
        petrol, diesel = 0, 0

    # Seller_Type: Dealer is the baseline (Individual = 0).
    individual = 1 if seller_type == "Individual" else 0

    # Transmission: Automatic is the baseline (Manual = 0).
    manual = 1 if transmission == "Manual" else 0

    # Car age, computed the same way as in training (current year - purchase year).
    age = datetime.datetime.now().year - year


    value_by_name = {
        "Age": age,
        "Year": age,
        "Present_Price": present_price,
        "Kms_Driven": kms_driven,
        "Owner": owner,
        "Diesel": diesel,
        "Fuel_Type_Diesel": diesel,
        "Petrol": petrol,
        "Fuel_Type_Petrol": petrol,
        "Individual": individual,
        "Seller_Type_Individual": individual,
        "Manual": manual,
        "Transmission_Manual": manual,
    }

    try:
        row = [value_by_name[col] for col in FEATURE_COLUMNS]
    except KeyError as missing:
        st.error(
            f"model.pkl expects a column named {missing} that this app doesn't know how "
            "to compute. Check the feature list printed at the end of the notebook."
        )
        st.stop()

    features = pd.DataFrame([row], columns=FEATURE_COLUMNS)

    try:
        prediction = model.predict(features)
        output = round(float(prediction[0]), 2)
        if output < 0:
            st.error("Sorry, you cannot sell this car (predicted negative price).")
        else:
            st.success(f"You can sell the car at **{output} lakhs**")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
