import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Airbnb – Szacuj cenę", layout="wide")
st.markdown(
    """
    <style>
        .stAppDeployButton, .stDeployButton { display: none; }
        #MainMenu { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Wczytywanie modelu...")
def load_price_model(path: str) -> dict:
    with open(path, "rb") as model_file:
        return pickle.load(model_file)


st.title("Orientacyjna wycena nowej oferty Airbnb")

model_path = Path("airbnb_price_model.pkl")
if not model_path.is_file():
    st.error(f"Nie znaleziono pliku modelu: {model_path.resolve()}")
    st.stop()

model_bundle = load_price_model(str(model_path.resolve()))
categories = model_bundle["xgb_categories"]
city_options = categories["city"]
room_options = categories["room_type"]
room_index = room_options.index("Entire home/apt") if "Entire home/apt" in room_options else 0


with st.form("new_listing_price_form"):
    city_col, room_col = st.columns(2)
    with city_col:
        prediction_city = st.selectbox("Miasto", city_options, index=0)
    with room_col:
        prediction_room = st.selectbox("Typ lokalu", room_options, index=room_index)

    capacity_col, bedrooms_col, beds_col, bathrooms_col = st.columns(4)
    with capacity_col:
        accommodates = st.number_input("Liczba gości", min_value=1, max_value=30, value=2)
    with bedrooms_col:
        bedrooms = st.number_input("Sypialnie", min_value=0, max_value=20, value=1)
    with beds_col:
        beds = st.number_input("Łóżka", min_value=0, max_value=30, value=1)
    with bathrooms_col:
        bathrooms = st.number_input("Łazienki", min_value=0.0, max_value=20.0, value=1.0, step=0.5)

    availability_days = st.slider("Dni dostępności w najbliższym roku", 0, 365, 180)

    flag_col1, flag_col2, flag_col3 = st.columns(3)
    with flag_col1:
        is_superhost = st.selectbox("Gospodarz ma status Superhost", ["Nie", "Tak"])
    with flag_col2:
        identity_verified = st.selectbox("Tożsamość gospodarza zweryfikowana", ["Tak", "Nie"])
    with flag_col3:
        has_availability = st.selectbox("Oferta ma dostępną rezerwację", ["Tak", "Nie"])

    submitted = st.form_submit_button("Oszacuj cenę")

if submitted:
    input_values = {
        "room_type": prediction_room,
        "city": prediction_city,
        "host_is_superhost": "t" if is_superhost == "Tak" else "f",
        "host_identity_verified": "t" if identity_verified == "Tak" else "f",
        "has_availability": "t" if has_availability == "Tak" else "f",
        "accommodates": accommodates,
        "bathrooms": bathrooms,
        "bedrooms": bedrooms,
        "beds": beds,
        "availability_30": min(availability_days, 30),
        "availability_60": min(availability_days, 60),
        "availability_90": min(availability_days, 90),
        "availability_365": availability_days,
    }
    model_input = pd.DataFrame([input_values], columns=model_bundle["feature_columns"])
    for column in model_bundle["categorical_columns"]:
        model_input[column] = pd.Categorical(
            model_input[column],
            categories=categories[column],
        )

    predicted_price = float(model_bundle["model"].predict(model_input)[0])
    if model_bundle.get("prediction_transform") == "exp":
        predicted_price = float(np.exp(predicted_price))

    st.metric("Szacowana cena za noc", f"{predicted_price:,.2f}".replace(",", " "))
    no_review_metrics = model_bundle["metrics"]["no_reviews_test"]
    st.warning(
        f"To tylko orientacyjna estymacja. Na ofertach bez opinii w teście "
        f"MAE wyniosło {no_review_metrics['MAE']:.0f} jednostek ceny "
        f"(MAPE {no_review_metrics['MAPE (%)']:.1f}%)."
    )