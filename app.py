import os
import pickle
from pathlib import Path
import gdown
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Airbnb EDA", layout="wide")
sns.set_style("whitegrid")
st.markdown(
    """
    <style>
        .stAppDeployButton, .stDeployButton { display: none; }
        #MainMenu { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_data(show_spinner="Wczytywanie danych...")
def load_from_gdrive(file_id: str) -> pd.DataFrame:
    output = "airbnb_train.csv"
    if not os.path.exists(output):
        url = f"https://drive.google.com/uc?id={file_id}"
        gdown.download(url, output, quiet=False)
    return pd.read_csv(output)

@st.cache_data(show_spinner="Wczytywanie danych...")
def load_from_path(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner="Wczytywanie pliku...")
def load_from_upload(uploaded_file) -> pd.DataFrame:
    return pd.read_csv(uploaded_file)


@st.cache_resource(show_spinner="Wczytywanie modelu...")
def load_price_model(path: str) -> dict:
    with open(path, "rb") as model_file:
        return pickle.load(model_file)


@st.cache_data
def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["beds_per_bedroom"] = df["beds"] / (df["bedrooms"] + 0.1)
    df["has_reviews"] = df["number_of_reviews"] > 0
    return df

st.sidebar.header("1. Źródło danych")
local_data_path = next(
    (
        path.resolve()
        for path in (Path("data/airbnb_train.csv"), Path("airbnb_train.csv"))
        if path.is_file()
    ),
    None,
)
source_options = [
    "Ścieżka lokalna / Colab",
    "Google Drive (ID pliku)",
    "Wgraj plik CSV",
]
source = st.sidebar.radio(
    "Wybierz źródło danych:",
    source_options,
    index=0 if local_data_path else 1,
)

housing = None
if source == "Google Drive (ID pliku)":
    file_id = st.sidebar.text_input("ID pliku z Google Drive -> \n1xqsfMebm22S27J7MW_bYxD2ZRBidTM5F", placeholder="np. 1AbC2dEf3GhI...")
    if file_id:
        housing = load_from_gdrive(file_id.strip())
elif source == "Ścieżka lokalna / Colab":
    default_path = (
        str(local_data_path)
        if local_data_path
        else "/content/drive/MyDrive/data/airbnb_train.csv"
    )
    path = st.sidebar.text_input("Ścieżka do pliku", value=default_path)
    if path and os.path.exists(path):
        housing = load_from_path(path)
    elif path:
        st.sidebar.warning("Nie znaleziono pliku pod tą ścieżką.")
else:
    uploaded = st.sidebar.file_uploader("Wybierz plik CSV", type=["csv"])
    if uploaded:
        housing = load_from_upload(uploaded)

st.title("Analiza ofert Airbnb")

if housing is None:
    st.info("Wybierz źródło danych w panelu bocznym po lewej, aby załadować zbiór.")
    st.stop()

housing = preprocess_data(housing)

st.sidebar.header("2. Ceny odstające")
outlier_mode = st.sidebar.radio(
    "Widok cen",
    ["Pokaż wszystkie", "Ukryj ceny odstające (tylko w widoku)"],
    index=0,
    help=(
        "Ceny odstające są oznaczane regułą IQR (1,5 × rozstęp międzykwartylowy). "
        "To flaga do analizy, nie dowód błędnych danych. Nic nie jest usuwane z CSV."
    ),
)
price_q1, price_q3 = housing["price"].quantile([0.25, 0.75])
price_iqr = price_q3 - price_q1
price_lower_fence = price_q1 - 1.5 * price_iqr
price_upper_fence = price_q3 + 1.5 * price_iqr
outlier_mask = ~housing["price"].between(price_lower_fence, price_upper_fence)
st.sidebar.caption(
    f"Reguła IQR oznacza {int(outlier_mask.sum()):,} ofert "
    f"({outlier_mask.mean():.1%}); ceny pozostają bez zmian."
)
visible_housing = housing
if outlier_mode == "Ukryj ceny odstające (tylko w widoku)":
    visible_housing = housing.loc[~outlier_mask]

st.sidebar.header("3. Filtry")
min_p, max_p = float(housing["price"].min()), float(housing["price"].max())
price_range = st.sidebar.slider("Zakres cen", min_p, max_p, (min_p, max_p))

all_rooms = sorted(visible_housing["room_type"].dropna().unique())
selected_rooms = st.sidebar.multiselect("Typ pokoju", all_rooms, default=all_rooms)

all_cities = sorted(visible_housing["city"].dropna().unique())
selected_cities = st.sidebar.multiselect("Miasta (puste = wszystkie)", all_cities, default=[])

filtered = visible_housing[
    (visible_housing["price"].between(price_range[0], price_range[1]))
    & (visible_housing["room_type"].isin(selected_rooms))
]
if selected_cities:
    filtered = filtered[filtered["city"].isin(selected_cities)]

if filtered.empty:
    st.warning("Brak danych dla wybranych filtrów.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Liczba ofert", f"{len(filtered):,}".replace(",", " "))
c2.metric("Liczba kolumn", filtered.shape[1])
c3.metric("Mediana ceny", f"{filtered['price'].median():.2f}")
c4.metric("Liczba miast", filtered["city"].nunique())

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Przegląd i braki",
    "Ceny i typy pokoi",
    "Miasta",
    "Nowe cechy i korelacje",
    "Ceny odstające",
    "Szacuj cenę",
])

with tab1: #Przegląd i braki
    st.subheader("Podgląd danych")
    st.dataframe(filtered.head(50), use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Top 15 kolumn z brakami")
        missing = filtered.isnull().sum().sort_values(ascending=False).head(15)
        st.dataframe(missing.rename("Braki"), use_container_width=True)
    with col_b:
        st.subheader("Statystyki opisowe (numeryczne)")
        st.dataframe(filtered.describe().T, use_container_width=True)

with tab2:
    st.subheader("Rozkład cen")
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.histplot(filtered["price"], bins=50, kde=True, ax=ax)
    ax.set_xlabel("Cena")
    ax.set_ylabel("Częstość")
    st.pyplot(fig)
    plt.close(fig)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Liczba ofert wg typu pokoju")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=filtered, x="room_type", order=filtered["room_type"].value_counts().index, ax=ax)
        ax.tick_params(axis="x", rotation=30)
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.subheader("Wpływ typu pokoju na cenę")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=filtered, x="room_type", y="price", ax=ax)
        ax.tick_params(axis="x", rotation=30)
        st.pyplot(fig)
        plt.close(fig)

with tab3:
    top_n = st.slider("Ile najpopularniejszych miast pokazać?", 5, 25, 10)
    top_cities = filtered["city"].value_counts().head(top_n).index
    df_cities = filtered[filtered["city"].isin(top_cities)]

    st.subheader(f"Rozkład cen w top {top_n} miastach")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=df_cities, x="city", y="price", order=top_cities, ax=ax)
    ax.tick_params(axis="x", rotation=45)
    st.pyplot(fig)
    plt.close(fig)

with tab4:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Czy oferta ma opinie?")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.countplot(data=filtered, x="has_reviews", ax=ax)
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.subheader("Podgląd nowych cech")
        st.dataframe(
            filtered[["beds", "bedrooms", "beds_per_bedroom", "number_of_reviews", "has_reviews"]].head(20),
            use_container_width=True,
        )

    st.subheader("Macierz korelacji cech numerycznych")
    num_cols = filtered.select_dtypes(include="number").columns.tolist()
    default_corr = [
        c for c in ["price", "accommodates", "bathrooms", "bedrooms", "beds", "beds_per_bedroom", "number_of_reviews", "review_scores_rating"]
        if c in num_cols
    ]
    chosen_cols = st.multiselect("Kolumny do korelacji", num_cols, default=default_corr)

    if len(chosen_cols) >= 2:
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(filtered[chosen_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
        st.pyplot(fig)
        plt.close(fig)

with tab5:
    st.subheader("Kontrola cen odstających")
    st.caption(
        "Reguła IQR wskazuje obserwacje nietypowe, ale nie rozstrzyga, czy są błędne. "
        "Ceny nie są automatycznie usuwane ani zmieniane."
    )
    outlier_summary = pd.DataFrame(
        [
            {
                "Granica": "Poniżej dolnej granicy",
                "Cena graniczna": price_lower_fence,
                "Liczba ofert": int((housing["price"] < price_lower_fence).sum()),
            },
            {
                "Granica": "Powyżej górnej granicy",
                "Cena graniczna": price_upper_fence,
                "Liczba ofert": int((housing["price"] > price_upper_fence).sum()),
            },
        ]
    )
    st.dataframe(outlier_summary.round(2), use_container_width=True, hide_index=True)

    outlier_columns = [
        column for column in [
            "id", "price", "city", "room_type", "property_type",
            "accommodates", "bedrooms", "beds", "bathrooms",
        ] if column in housing.columns
    ]
    st.subheader("Najdroższe oferty oznaczone przez IQR")
    st.dataframe(
        housing.loc[housing["price"] > price_upper_fence, outlier_columns]
        .sort_values("price", ascending=False)
        .head(50),
        use_container_width=True,
        hide_index=True,
    )

with tab6:
    st.subheader("Orientacyjna wycena nowej oferty")
    model_path = Path("airbnb_price_model.pkl")
    if not model_path.is_file():
        st.error(f"Nie znaleziono pliku modelu: {model_path.resolve()}")
    else:
        model_bundle = load_price_model(str(model_path.resolve()))
        categories = model_bundle["xgb_categories"]
        city_options = categories["city"]
        room_options = categories["room_type"]
        most_common_city = housing["city"].mode().iloc[0]
        city_index = city_options.index(most_common_city) if most_common_city in city_options else 0
        room_index = room_options.index("Entire home/apt") if "Entire home/apt" in room_options else 0

        st.caption(
            "Model nie pyta o koordynaty ani opinie. Cena jest podawana w jednostkach "
            "ze źródłowego zbioru danych, bez przeliczania waluty."
        )
        with st.form("new_listing_price_form"):
            city_col, room_col = st.columns(2)
            with city_col:
                prediction_city = st.selectbox("Miasto", city_options, index=city_index)
            with room_col:
                prediction_room = st.selectbox("Typ lokalu", room_options, index=room_index)

            capacity_col, bedrooms_col, beds_col, bathrooms_col = st.columns(4)
            max_accommodates = max(1, int(pd.to_numeric(housing["accommodates"], errors="coerce").max()))
            max_bedrooms = max(0, int(pd.to_numeric(housing["bedrooms"], errors="coerce").max()))
            max_beds = max(0, int(pd.to_numeric(housing["beds"], errors="coerce").max()))
            max_bathrooms = max(0.0, float(pd.to_numeric(housing["bathrooms"], errors="coerce").max()))
            with capacity_col:
                accommodates = st.number_input("Liczba gości", min_value=1, max_value=max_accommodates, value=min(2, max_accommodates))
            with bedrooms_col:
                bedrooms = st.number_input("Sypialnie", min_value=0, max_value=max_bedrooms, value=min(1, max_bedrooms))
            with beds_col:
                beds = st.number_input("Łóżka", min_value=0, max_value=max_beds, value=min(1, max_beds))
            with bathrooms_col:
                bathrooms = st.number_input("Łazienki", min_value=0.0, max_value=max_bathrooms, value=min(1.0, max_bathrooms), step=0.5)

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