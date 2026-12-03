import pickle
import warnings
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "car_price_model.pkl"
DATA_PATH = BASE_DIR / "car_prediction_dataset_2500_rows(1).csv"

st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------- Professional UI styling --------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', Arial, sans-serif;
    }

    .stApp {
        background: #f4f7fb;
    }

    .block-container {
        max-width: 1400px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #13233f;
        border-right: 1px solid #203657;
    }

    [data-testid="stSidebar"] * {
        color: #f4f7fb !important;
    }

    .side-brand {
        font-size: 23px;
        font-weight: 800;
        letter-spacing: -0.4px;
        margin-bottom: 5px;
    }

    .side-tagline {
        color: #b9c7dc !important;
        font-size: 13px;
        line-height: 1.55;
        margin-bottom: 22px;
    }

    .side-section-title {
        font-size: 12px;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #9fb2cf !important;
        margin-top: 24px;
        margin-bottom: 9px;
    }

    .side-card {
        background: rgba(255,255,255,0.07);
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 13px;
        padding: 13px 14px;
        margin-bottom: 9px;
    }

    .side-card-title {
        font-weight: 700;
        font-size: 14px;
        margin-bottom: 4px;
    }

    .side-card-text {
        color: #c9d4e5 !important;
        font-size: 12px;
        line-height: 1.55;
    }

    /* Header */
    .hero {
        background: linear-gradient(135deg, #ffffff 0%, #eef4ff 100%);
        border: 1px solid #e2e9f3;
        border-radius: 22px;
        padding: 28px 32px;
        margin-bottom: 22px;
        box-shadow: 0 8px 30px rgba(28, 53, 87, 0.06);
    }

    .hero-title {
        color: #14213d;
        font-size: 43px;
        line-height: 1.1;
        font-weight: 800;
        letter-spacing: -1.2px;
        margin: 0;
    }

    .hero-subtitle {
        color: #64748b;
        font-size: 16px;
        line-height: 1.6;
        margin-top: 9px;
        max-width: 760px;
    }

    .badge {
        display: inline-block;
        margin-top: 15px;
        padding: 6px 11px;
        border-radius: 999px;
        background: #e8f0ff;
        color: #315b9b;
        font-size: 12px;
        font-weight: 700;
    }

    /* Stats */
    .stat-card {
        background: #ffffff;
        border: 1px solid #e4eaf2;
        border-radius: 17px;
        padding: 17px 18px;
        box-shadow: 0 6px 20px rgba(28, 53, 87, 0.05);
        min-height: 100px;
    }

    .stat-value {
        color: #14213d;
        font-size: 27px;
        font-weight: 800;
        line-height: 1.2;
    }

    .stat-label {
        color: #718096;
        font-size: 12px;
        font-weight: 600;
        margin-top: 6px;
    }

    /* Sections */
    .section-title {
        color: #14213d;
        font-size: 23px;
        font-weight: 800;
        margin: 25px 0 4px;
        letter-spacing: -0.3px;
    }

    .section-description {
        color: #718096;
        font-size: 14px;
        margin-bottom: 16px;
    }

    .input-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 18px;
        padding: 19px 20px 13px;
        box-shadow: 0 6px 22px rgba(28, 53, 87, 0.045);
        margin-bottom: 14px;
    }

    .input-card-title {
        color: #26364f;
        font-size: 15px;
        font-weight: 800;
        margin-bottom: 2px;
    }

    .input-card-subtitle {
        color: #8a96a8;
        font-size: 12px;
        margin-bottom: 10px;
    }

    /* Main-area Streamlit labels */
    [data-testid="stMain"] label,
    [data-testid="stMain"] label p {
        color: #26364f !important;
        font-weight: 650 !important;
        font-size: 13px !important;
    }

    [data-testid="stMain"] input,
    [data-testid="stMain"] textarea {
        color: #172033 !important;
    }

    [data-testid="stMain"] [data-baseweb="select"] > div {
        background: #ffffff !important;
        border-color: #d7e0ec !important;
        color: #172033 !important;
        border-radius: 10px !important;
    }

    [data-testid="stMain"] [data-baseweb="select"] span {
        color: #172033 !important;
    }

    [data-testid="stMain"] input {
        background: #ffffff !important;
        border: 1px solid #d7e0ec !important;
        border-radius: 10px !important;
    }

    /* Buttons */
    div.stButton > button {
        border-radius: 11px;
        min-height: 3.2em;
        font-size: 15px;
        font-weight: 750;
        border: 0;
        box-shadow: 0 7px 18px rgba(40, 91, 165, 0.18);
    }

    div.stButton > button:hover {
        transform: translateY(-1px);
    }

    /* Prediction */
    .prediction-card {
        background: linear-gradient(135deg, #13233f 0%, #254d7f 100%);
        border-radius: 21px;
        padding: 29px 30px;
        color: white;
        text-align: center;
        margin-top: 12px;
        box-shadow: 0 13px 35px rgba(19, 35, 63, 0.20);
    }

    .prediction-label {
        color: #cbd8eb;
        font-size: 13px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .prediction-value {
        color: white;
        font-size: 43px;
        font-weight: 800;
        margin: 7px 0 3px;
        letter-spacing: -1px;
    }

    .prediction-note {
        color: #d5dfed;
        font-size: 12px;
    }

    /* About / info */
    .about-box {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 18px;
        padding: 22px 24px;
        margin-top: 20px;
    }

    .about-heading {
        color: #14213d;
        font-size: 19px;
        font-weight: 800;
        margin-bottom: 8px;
    }

    .about-text {
        color: #5f6b7a;
        font-size: 13px;
        line-height: 1.75;
    }

    .feature-pill {
        display: inline-block;
        background: #f0f4f9;
        color: #334155;
        padding: 6px 10px;
        border-radius: 8px;
        font-size: 11px;
        font-weight: 650;
        margin: 4px 4px 0 0;
    }

    .footer {
        text-align: center;
        color: #8a96a8;
        font-size: 11px;
        margin-top: 35px;
        padding-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------- Load files --------------------
@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def build_encoder(data):
    categorical_cols = ["Brand", "Fuel_Type", "Body_Type"]
    encoder = OneHotEncoder(sparse_output=False)
    encoder.fit(data[categorical_cols])
    return encoder


try:
    model = load_model()
    df = load_data()
    encoder = build_encoder(df)
except Exception as e:
    st.error("Model or dataset could not be loaded.")
    st.code(str(e))
    st.stop()

# -------------------- Sidebar: real-world About section --------------------
with st.sidebar:
    st.markdown('<div class="side-brand">🚗 Car Price Predictor</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="side-tagline">A machine-learning based application for estimating the market price of a used car.</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-section-title">About the Project</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="side-card"><div class="side-card-title">Purpose</div>'
        '<div class="side-card-text">Enter the specifications of a car and get an estimated price from the trained Linear Regression model.</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-section-title">Model Information</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="side-card"><div class="side-card-title">Algorithm</div>'
        '<div class="side-card-text">Linear Regression<br>Target: Price_Lakh</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-card"><div class="side-card-title">Dataset</div>'
                f'<div class="side-card-text">{len(df):,} car records<br>'
                f'{df["Brand"].nunique()} brands • {df["Fuel_Type"].nunique()} fuel types • '
                f'{df["Body_Type"].nunique()} body types</div></div>',
                unsafe_allow_html=True)

    st.markdown('<div class="side-section-title">How It Works</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="side-card"><div class="side-card-text">'
        '1. Enter car specifications<br>'
        '2. Categorical values are One-Hot Encoded<br>'
        '3. The trained model generates the estimated price'
        '</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-section-title">Model Inputs</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="side-card"><div class="side-card-text">'
        'Brand • Year • Fuel Type • Body Type<br>'
        'Engine CC • Mileage • KM Driven • Owner Count'
        '</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-section-title">Disclaimer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="side-card"><div class="side-card-text">The result is a model-based estimate and should not be treated as an official market quotation.</div></div>',
        unsafe_allow_html=True,
    )

# -------------------- Main hero --------------------
st.markdown(
    '<div class="hero">'
    '<div class="hero-title">Car Price Predictor</div>'
    '<div class="hero-subtitle">Estimate the price of a car from its specifications using a trained machine-learning model.</div>'
    '<span class="badge">LINEAR REGRESSION • USED CAR PRICE ESTIMATION</span>'
    '</div>',
    unsafe_allow_html=True,
)

# -------------------- Stats --------------------
m1, m2, m3, m4 = st.columns(4)
stat_data = [
    (f"{len(df):,}", "Training Records"),
    (str(df["Brand"].nunique()), "Brands"),
    (str(df["Fuel_Type"].nunique()), "Fuel Types"),
    (str(df["Body_Type"].nunique()), "Body Types"),
]
for col, (value, label) in zip([m1, m2, m3, m4], stat_data):
    with col:
        st.markdown(
            f'<div class="stat-card"><div class="stat-value">{value}</div>'
            f'<div class="stat-label">{label}</div></div>',
            unsafe_allow_html=True,
        )

# -------------------- Input section --------------------
st.markdown('<div class="section-title">Enter Vehicle Details</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-description">Provide the vehicle information below. Use the labels and units to enter realistic values.</div>',
    unsafe_allow_html=True,
)

# Basic information card
st.markdown(
    '<div class="input-card"><div class="input-card-title">Basic Information</div>'
    '<div class="input-card-subtitle">Select the vehicle category and manufacturing year.</div></div>',
    unsafe_allow_html=True,
)

c1, c2, c3 = st.columns(3)
with c1:
    brand = st.selectbox(
        "Car Brand",
        sorted(df["Brand"].unique()),
        help="Select the manufacturer/brand of the car.",
    )
with c2:
    fuel_type = st.selectbox(
        "Fuel Type",
        sorted(df["Fuel_Type"].unique()),
        help="Select the fuel used by the car.",
    )
with c3:
    body_type = st.selectbox(
        "Body Type",
        sorted(df["Body_Type"].unique()),
        help="Select the body style of the car.",
    )

# Numeric information card
st.markdown(
    '<div class="input-card"><div class="input-card-title">Vehicle Specifications</div>'
    '<div class="input-card-subtitle">Enter the technical and usage details of the vehicle.</div></div>',
    unsafe_allow_html=True,
)

n1, n2, n3, n4 = st.columns(4)
with n1:
    year = st.number_input(
        "Manufacturing Year",
        min_value=int(df["Year"].min()),
        max_value=int(df["Year"].max()),
        value=int(df["Year"].median()),
        step=1,
        help="Enter the year in which the car was manufactured.",
    )
with n2:
    engine_cc = st.number_input(
        "Engine Capacity (CC)",
        min_value=float(df["Engine_CC"].min()),
        max_value=float(df["Engine_CC"].max()),
        value=float(df["Engine_CC"].median()),
        step=50.0,
        help="Engine displacement in cubic centimetres (CC).",
    )
with n3:
    mileage = st.number_input(
        "Mileage (KMPL)",
        min_value=float(df["Mileage_KMPL"].min()),
        max_value=float(df["Mileage_KMPL"].max()),
        value=float(df["Mileage_KMPL"].median()),
        step=0.1,
        help="Fuel efficiency in kilometres per litre.",
    )
with n4:
    km_driven = st.number_input(
        "Kilometres Driven (KM)",
        min_value=float(df["KM_Driven"].min()),
        max_value=float(df["KM_Driven"].max()),
        value=float(df["KM_Driven"].median()),
        step=1000.0,
        help="Total distance driven by the vehicle.",
    )

n5, n6, n7, n8 = st.columns(4)
with n5:
    owner_count = st.number_input(
        "Number of Previous Owners",
        min_value=int(df["Owner_Count"].min()),
        max_value=int(df["Owner_Count"].max()),
        value=int(df["Owner_Count"].median()),
        step=1,
        help="Number of previous owners of the vehicle.",
    )
with n6:
    st.empty()
with n7:
    st.empty()
with n8:
    st.empty()

st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

# -------------------- Prediction --------------------
predict_col, note_col = st.columns([1, 2])
with predict_col:
    predict_clicked = st.button("🔮  Estimate Car Price", type="primary", use_container_width=True)
with note_col:
    st.markdown(
        '<div style="padding:9px 0;color:#718096;font-size:12px;line-height:1.5;">'
        '<b>Model note:</b> Transmission is not included because it was not part of the supplied trained model features.'
        '</div>',
        unsafe_allow_html=True,
    )

if predict_clicked:
    try:
        categorical_input = pd.DataFrame(
            {
                "Brand": [brand],
                "Fuel_Type": [fuel_type],
                "Body_Type": [body_type],
            }
        )

        encoded = encoder.transform(categorical_input)
        encoded_cols = encoder.get_feature_names_out(
            ["Brand", "Fuel_Type", "Body_Type"]
        )
        encoded_df = pd.DataFrame(encoded, columns=encoded_cols)

        numeric_df = pd.DataFrame(
            {
                "Year": [year],
                "Engine_CC": [engine_cc],
                "Mileage_KMPL": [mileage],
                "KM_Driven": [km_driven],
                "Owner_Count": [owner_count],
            }
        )

        input_df = pd.concat([numeric_df, encoded_df], axis=1)

        if input_df.shape[1] != model.n_features_in_:
            st.error(
                f"Input has {input_df.shape[1]} features, but the saved model expects {model.n_features_in_}."
            )
            st.stop()

        prediction = float(model.predict(input_df)[0])

        st.markdown(
            f'<div class="prediction-card">'
            f'<div class="prediction-label">Estimated Car Price</div>'
            f'<div class="prediction-value">₹ {prediction:,.2f} Lakh</div>'
            f'<div class="prediction-note">Generated by the supplied Linear Regression model</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.success("Prediction generated successfully.")

        with st.expander("View processed model input"):
            st.dataframe(input_df, use_container_width=True)

    except Exception as e:
        st.error("Prediction failed.")
        st.exception(e)

# -------------------- About section --------------------
st.markdown(
    '<div class="about-box">'
    '<div class="about-heading">About this application</div>'
    '<div class="about-text">'
    'Car Price Predictor is a machine-learning application designed to estimate a vehicle\'s price from its available specifications. '
    'The application uses the supplied Linear Regression model and applies One-Hot Encoding to the categorical vehicle attributes before prediction.'
    '</div>'
    '<div style="margin-top:12px">'
    '<span class="feature-pill">Linear Regression</span>'
    '<span class="feature-pill">One-Hot Encoding</span>'
    '<span class="feature-pill">Python</span>'
    '<span class="feature-pill">Pandas</span>'
    '<span class="feature-pill">Scikit-learn</span>'
    '<span class="feature-pill">Streamlit</span>'
    '</div>'
    '</div>',
    unsafe_allow_html=True,
)

# -------------------- Dataset preview --------------------
with st.expander("View Dataset Preview"):
    st.dataframe(df.head(10), use_container_width=True)

st.markdown(
    '<div class="footer">Car Price Predictor • Machine Learning Project • Built with Streamlit</div>',
    unsafe_allow_html=True,
)
