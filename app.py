import datetime
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Page Configuration
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
)

# Load Saved Models
@st.cache_resource
def load_models():
    model = joblib.load("house_price_model.joblib")
    kmeans = joblib.load("kmeans_cluster.joblib")
    feature_columns = joblib.load("feature_columns.joblib")
    return model, kmeans, feature_columns

try:
    model, kmeans, feature_columns = load_models()
except FileNotFoundError:
    st.error("Model files not found! Please run `python train_model.py` first.")
    st.stop()

# Header
st.title("🏠 House Price Prediction System")
st.markdown(
    "Enter property specifications and location coordinates below to estimate market value."
)
st.divider()

# Input Layout
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("📐 Area & Rooms")
    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=15, value=3)
    bathrooms = st.number_input("Bathrooms", min_value=0.5, max_value=10.0, value=2.25, step=0.25)
    floors = st.number_input("Floors", min_value=1.0, max_value=4.0, value=2.0, step=0.5)
    sqft_living = st.number_input("Living Area (sq.ft)", min_value=300, max_value=15000, value=2000)
    sqft_lot = st.number_input("Lot Area (sq.ft)", min_value=500, max_value=1000000, value=5000)
    sqft_above = st.number_input("Sq.ft Above Ground", min_value=300, max_value=10000, value=1600)
    sqft_basement = st.number_input("Basement Area (sq.ft)", min_value=0, max_value=5000, value=400)

with col2:
    st.subheader("🏗️ Condition & Quality")
    grade = st.slider("Construction Grade (1-13)", min_value=1, max_value=13, value=7)
    condition = st.slider("Condition Rating (1-5)", min_value=1, max_value=5, value=3)
    waterfront = st.selectbox(
        "Waterfront View?", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No"
    )
    view = st.slider("View Rating (0-4)", min_value=0, max_value=4, value=0)
    yr_built = st.number_input("Year Built", min_value=1900, max_value=2026, value=1998)
    renovated = st.selectbox(
        "Renovated?", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No"
    )
    sale_date = st.date_input("Expected Sale Date", value=datetime.date(2015, 5, 15))

with col3:
    st.subheader("📍 Location & Neighborhood")
    zipcode = st.number_input("Zipcode", min_value=98001, max_value=98199, value=98103)
    lat = st.number_input("Latitude", min_value=47.15, max_value=47.78, value=47.6512, format="%.4f")
    long = st.number_input("Longitude", min_value=-122.52, max_value=-121.31, value=-122.3468, format="%.4f")
    sqft_living15 = st.number_input("Avg Neighbor Living Area (sq.ft)", min_value=300, max_value=10000, value=1850)
    sqft_lot15 = st.number_input("Avg Neighbor Lot Area (sq.ft)", min_value=500, max_value=500000, value=5000)

    # Live Map Pin
    st.map(pd.DataFrame({"lat": [lat], "lon": [long]}), zoom=10, height=180)

st.divider()

btn_col1, btn_col2 = st.columns([4, 1])

with btn_col1:
    predict_clicked = st.button("💰 Predict House Price", type="primary", use_container_width=True)

with btn_col2:
    if st.button("🔄 Reset", use_container_width=True):
        st.rerun()

if predict_clicked:
    # Compute spatial cluster
    cluster = int(kmeans.predict(np.array([[lat, long]]))[0])

    # Assemble DataFrame
    input_df = pd.DataFrame([{
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "sqft_living": sqft_living,
        "sqft_lot": sqft_lot,
        "floors": floors,
        "waterfront": waterfront,
        "view": view,
        "condition": condition,
        "grade": grade,
        "sqft_above": sqft_above,
        "sqft_basement": sqft_basement,
        "yr_built": yr_built,
        "zipcode": zipcode,
        "sqft_living15": sqft_living15,
        "sqft_lot15": sqft_lot15,
        "Year": sale_date.year,
        "Month": sale_date.month,
        "Day": sale_date.day,
        "renovated": renovated,
        "lat_long_cluster": cluster,
    }])[feature_columns]

    # Predict
    predicted_price = model.predict(input_df)[0]

    # Display Results
    res_col1, res_col2 = st.columns(2)
    with res_col1:
        st.success(f"### Estimated Market Price: **${predicted_price:,.2f}**")
    with res_col2:
        st.info(f"### Geographic Cluster: **Zone {cluster}** | Price/Sq.Ft: **${predicted_price / sqft_living:,.2f}**")