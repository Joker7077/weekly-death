import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Page Config
st.set_page_config(page_title="Global Health Tracker", page_icon="📉", layout="wide")

# Custom Dashboard Styling
st.markdown("""
    <style>
    .main { background-color: #ffffff; }
    .stHeader { background-color: #1a1a1a; padding: 20px; border-radius: 10px; color: white; }
    .card {
        padding: 25px;
        border-radius: 12px;
        border: 1px solid #e0e0e0;
        background-color: #fcfcfc;
        text-align: center;
    }
    .big-number { font-size: 50px; font-weight: bold; color: #d9534f; }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_assets():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('encoders.pkl', 'rb') as f:
        assets = pickle.load(f)
    return model, assets

try:
    model, assets = load_assets()

    # --- TOP NAVIGATION ---
    st.markdown('<div class="stHeader"><h1>🌍 Global Mortality Prediction Dashboard</h1></div>', unsafe_allow_html=True)
    st.write("Predicting weekly death trends using Machine Learning (Linear Regression).")
    
    st.markdown("### 🔍 Configure Analysis Parameters")
    
    # Using columns for a top-bar filter feel
    f1, f2, f3 = st.columns(3)
    with f1:
        country = st.selectbox("Select Country/Region", assets['country_list'])
    with f2:
        week = st.number_input("Week of Year (1-52)", 1, 52, 20)
    with f3:
        # Auto-fill population based on country for better UX
        default_pop = int(assets['population_map'].get(country, 1000000))
        population = st.number_input("Expected Population", value=default_pop)

    st.markdown("---")

    # --- PREDICTION SECTION ---
    if st.button("🚀 Run ML Projection"):
        # Encode
        country_enc = assets['le_country'].transform([country])[0]
        
        # Predict
        input_data = np.array([[country_enc, week, population]])
        prediction = model.predict(input_data)[0]

        # Dashboard Result Display
        st.subheader("📊 Statistical Projections")
        
        m1, m2 = st.columns([2, 1])
        
        with m1:
            st.markdown(f"""
                <div class="card">
                    <p style="color: #666; font-size: 1.2em;">Predicted Total Deaths for Week {week}</p>
                    <div class="big-number">{int(prediction):,}</div>
                    <p>Estimated fatalities based on historical population density.</p>
                </div>
            """, unsafe_allow_html=True)
            
        with m2:
            st.info("**Trend Analysis**")
            st.write(f"Region: {country}")
            st.write(f"Week Segment: {'Spring/Autumn' if 10 < week < 40 else 'Winter/Summer Peak'}")
            st.progress(min(max(week/52, 0.0), 1.0))

    # --- INFO SECTION ---
    with st.expander(" About this Model"):
        st.write("""
            This Linear Regression model analyzes the relationship between population size 
            and temporal cycles (weeks) to forecast mortality rates. 
            It is designed for public health planning and resource allocation.
        """)

except Exception as e:
    st.error("Assets not found. Please run the training script first!")