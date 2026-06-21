# streamlit_app.py
# The Ultimate Car Data Dashboard - Over 20 visualizations, advanced ML recommender, and a dedicated search page.

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
import plotly.figure_factory as ff
import os

# -------------------------
# Configuration & Page Setup
# -------------------------
st.set_page_config(page_title="My Dashboard", page_icon="🚗", layout="wide")

# Fallback path (change to your path if you want auto-load)
FALLBACK_CSV_PATH = "data_to_powerpi.csv"

# -------------------------
# Advanced CSS + JS (Dark-blue theme)
# -------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
[data-testid="stAppViewContainer"] { 
    background-color: #0c1b3b; 
    background-image: radial-gradient(at 10% 80%, #152c50, #0c1b3b 80%),
                      linear-gradient(45deg, rgba(2,126,251,0.05) 5%, transparent 5%),
                      linear-gradient(-45deg, rgba(3,255,204,0.05) 5%, transparent 5%);
    background-size: 20px 20px;
}
.streamlit-expanderHeader { font-weight: 700; }
.header { width: 100%; padding: 18px 24px; border-radius: 12px; background: linear-gradient(90deg,#081229 0%, #06243a 50%, #092b3f 100%); box-shadow: 0 10px 30px rgba(3,10,25,0.6); margin-bottom: 18px; color: #e6f2ff; }
.header h1{ margin:0; font-size:26px; letter-spacing:0.6px; text-shadow: 0 0 10px #03ffc4, 0 0 20px #03ffc4; }
.header p{ margin:0; color:#b8d6ff; opacity:0.8; }
.header:after{ content: ""; display:block; height:3px; margin-top:10px; border-radius:6px; background: linear-gradient(90deg, rgba(2,126,251,0.9), rgba(3,255,204,0.7)); animation: slide 6s linear infinite; }
@keyframes slide { 0%{background-position:0%} 100%{background-position:200%} }
.card { background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01)); border-radius: 12px; padding: 14px; box-shadow: 0 6px 20px rgba(3,6,12,0.45); border: 1px solid rgba(255,255,255,0.03); transition: transform 0.18s ease, box-shadow 0.18s ease; }
.card:hover{ transform: translateY(-6px); box-shadow: 0 14px 40px rgba(2,8,20,0.6); }
.caption { color: #9ec9ff; font-size:13px; margin-top:8px; }
.insight { color: #cbe7ff; font-size:13px; margin-top:6px; opacity:0.9; }
h2, h3 { text-shadow: 0 0 8px #0280fb, 0 0 15px #0280fb; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#071428,#041e2f); border-right: 1px solid rgba(255,255,255,0.03); }

/* Updated Button Style */
.stButton>button {
    background: linear-gradient(90deg,#0280fb,#03ffc4) !important;
    color: #001219 !important;
    font-weight: 700;
    box-shadow: 0 4px 15px rgba(3,255,204,0.3);
    transition: all 0.2s ease-in-out;
}
.stButton>button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(3,255,204,0.5);
    background: linear-gradient(90deg,#03ffc4,#0280fb) !important;
}

/* NEW CSS: Hover effect with shadow for all images */
img {
    filter: drop-shadow(0 4px 8px rgba(0, 0, 0, 0.45));
    transition: transform 0.3s ease, filter 0.3s ease;
}
img:hover {
    transform: translateY(-5px) scale(1.05);
    filter: drop-shadow(0 8px 16px rgba(0, 0, 0, 0.6));
}

/* NEW: Card for Expensive Cars */
.expensive-card {
    background: linear-gradient(180deg, rgba(255, 50, 50, 0.05), rgba(255, 50, 50, 0.02));
    border: 1px solid rgba(255, 50, 50, 0.2);
    box-shadow: 0 4px 15px rgba(255, 50, 50, 0.2);
    color: #ffb8b8;
    text-align: center;
    position: relative;
    overflow: hidden;
    padding: 10px;
    height: 100px;
}
.expensive-card::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: linear-gradient(45deg, transparent, rgba(255, 50, 50, 0.1), transparent);
    animation: rotate 6s linear infinite;
}

/* NEW: Card for Cheapest Cars */
.cheapest-card {
    background: linear-gradient(180deg, rgba(3, 255, 204, 0.05), rgba(3, 255, 204, 0.02));
    border: 1px solid rgba(3, 255, 204, 0.2);
    box-shadow: 0 4px 15px rgba(3, 255, 204, 0.2);
    color: #b8ffeb;
    text-align: center;
    position: relative;
    overflow: hidden;
    padding: 10px;
    height: 100px;
}
.cheapest-card::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: linear-gradient(45deg, transparent, rgba(3, 255, 204, 0.1), transparent);
    animation: rotate 6s linear infinite;
}

@keyframes rotate {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}

.scrolling-container {
    overflow: hidden;
    white-space: nowrap;
    position: relative;
    padding: 10px 0;
    margin-bottom: 20px;
}
.scrolling-wrapper {
    display: inline-block;
    animation: scroll-left 40s linear infinite;
}
.scrolling-wrapper-reverse {
    display: inline-block;
    animation: scroll-right 40s linear infinite;
}
.scrolling-item {
    display: inline-block;
    width: 200px;
    margin-right: 20px;
    vertical-align: top;
}
.scrolling-item img {
    width: 100%;
    height: auto;
    object-fit: contain;
    filter: drop-shadow(0 4px 8px rgba(0, 0, 0, 0.45));
}
.scrolling-item-card {
    display: inline-block;
    width: 200px;
    margin-right: 20px;
    vertical-align: top;
    height: 120px;
    padding: 10px;
    border-radius: 10px;
    text-align: center;
    box-shadow: 0 5px 15px rgba(0,0,0,0.5);
    background: linear-gradient(180deg, rgba(255,255,255,0.05), rgba(255,255,255,0.01));
    color: #cbe7ff;
    position: relative;
    overflow: hidden;
}
.scrolling-item-card h5 {
    font-size: 14px;
    margin: 5px 0;
    white-space: normal;
    word-break: break-word;
}
.scrolling-item-card p {
    font-size: 12px;
    margin: 0;
    color: #9ec9ff;
}

@keyframes scroll-left {
    0% { transform: translateX(0); }
    100% { transform: translateX(-100%); }
}

@keyframes scroll-right {
    0% { transform: translateX(-100%); }
    100% { transform: translateX(0%); }
}

div[data-testid="stSidebar"]::-webkit-scrollbar { width: 8px; }
div[data-testid="stSidebar"]::-webkit-scrollbar-thumb { background: rgba(3,120,251,0.25); border-radius: 10px; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
MICRO_JS = """
<script>
const header = document.querySelector('.header h1');
if (header) {
  header.style.opacity = 0;
  header.style.transform = 'translateY(-6px)';
  setTimeout(()=> {
    header.style.transition = 'all 0.6s ease';
    header.style.opacity = 1;
    header.style.transform = 'translateY(0px)';
  }, 300);
}
</script>
"""

# -------------------------
# URL Handling (User editable)
# -------------------------
# IMPORTANT: All images are now expected to be .png
CAR_IMAGE_PATHS = {
    "Porsche 911": "images/porsche-911.png",
    "BMW M4": "images/bmw-m4.png",
    "Audi R8": "images/audi-r8.png",
    "Bugatti Veyron 16.4": "images/bugatti-veyron.png",
    "Ferrari 458": "images/ferrari-458.png",
    "Ferrari Enzo": "images/ferrari_enzo.png",
    "Maybach Landaulet": "images/maybach -landaulet.png",
    "Lamborghini Aventador": "images/lamborghini-aventador.png",
    "Chrysler Le Baron": "images/chrysler_le_baron.png",
    "Ford E-150": "images/ford-e-150.png",
    "Chevrolet Sonic": "images/chevrolet-sonic.png",
    "Chevrolet Lumina": "images/chevrolet-lumina.png",
    "Volvo 240": "images/volvo_240.png",
    "Dodge Ram 50 Pickup": "images/dodge_ram_50_pickup.png",
    "Kia Rio": "images/kia-rio.png",
    "Dodge Dart": "images/dodge-dart.png",
    "Honda Fit": "images/honda-fit.png",
    "Nissan Versa": "images/nissan-versa.png",
    "Mercedes-Benz": "images/mercedes-benz.png",
    "BMW": "images/bmw.png",
    "Audi": "images/audi.png",
    "Hyundai": "images/hyundai.png",
    "Volkswagen": "images/volkswagen.png",
    "Toyota": "images/toyota.png",
    "Ford": "images/ford.png",
    "Chevrolet": "images/chevrolet.png",
    "Tesla": "images/tesla.png",
    "Dodge": "images/dodge.png",
    "Honda": "images/honda.png",
    "Nissan": "images/nissan.png",
    "Kia": "images/kia.png",
    "Unknown": "images/no-picture.png",
    "Genesis": "images/genesis.png",
    "Maybach": "images/maybach.png",
    "Rolls-Royce": "images/rolls-royce.png",
    "Bentley": "images/bentley.png",
    "Spyker": "images/spyker.png",
    "Alfa Romeo": "images/alfa-romeo.png",
    "McLaren": "images/mclaren.png",
    "Plymouth": "images/plymouth.png",
    "Oldsmobile": "images/oldsmobile.png",
    "Suzuki": "images/suzuki.png",
    "Scion": "images/scion.png",
    "Pontiac": "images/pontiac.png"
}

COUNTRY_IMAGE_PATHS = {
    "Germany": "images/germany.png",
    "Japan": "images/japan.png",
    "USA": "images/usa.png",
    "South Korea": "images/korea.png",
    "Italy": "images/italy.png",
    "Sweden": "images/sweden.png",
    "France": "images/france.png",
    "Netherlands": "images/netherlands.png",
    "UK": "images/uk.png",
    "Mexico": "images/mexico.png",
    "Canada": "images/canada.png"
}

# The spinning car GIF file (NOW A DIRECT URL)
SPINNING_CAR_GIF = "images/my_logo.png"
# User's logo file
USER_LOGO_PNG = "images/my_logo.png"

# Reusable spinner car block
def spinning_car_block():
    st.image(USER_LOGO_PNG, width=200)

# -------------------------
# Load & Prepare Data
# -------------------------
@st.cache_data
def load_and_prepare_data(uploaded_file):
    if uploaded_file is None:
        return None
        
    df = pd.read_csv(uploaded_file)
    
    def normalize_column_names(df):
        mapping = {c: c.strip() for c in df.columns}
        df = df.rename(columns=mapping)
        cols_lower = [c.lower() for c in df.columns]
        for c in df.columns:
            low = c.lower()
            if 'price' in low or 'msrp' in low: df = df.rename(columns={c: 'MSRP'})
            if 'make' in low: df = df.rename(columns={c: 'Make'})
            if 'model' in low: df = df.rename(columns={c: 'Model'})
            if 'year' in low: df = df.rename(columns={c: 'Year'})
            if 'engine' in low and 'fuel' in low: df = df.rename(columns={c: 'Engine Fuel Type'})
            if 'hp' in low: df = df.rename(columns={c: 'Engine HP'})
            if 'cyl' in low: df = df.rename(columns={c: 'Engine Cylinders'})
            if 'trans' in low: df = df.rename(columns={c: 'Transmission Type'})
            if 'driven' in low and 'wheels' in low: df = df.rename(columns={c: 'Driven_Wheels'})
            if 'door' in low: df = df.rename(columns={c: 'Number of Doors'})
            if 'vehicle size' in low: df = df.rename(columns={c: 'Vehicle Size'})
            if 'vehicle style' in low: df = df.rename(columns={c: 'Vehicle Style'})
            if 'pop' in low: df = df.rename(columns={c: 'Popularity'})
            if 'country' in low: df = df.rename(columns={c: 'Country'})
        return df

    df = normalize_column_names(df)
    
    required_cols = ['Make', 'Model', 'Year', 'MSRP', 'Engine HP', 'Engine Cylinders', 'Popularity', 'Vehicle Style', 'Transmission Type', 'Number of Doors', 'Country']
    for col in required_cols:
        if col not in df.columns:
            st.warning(f"Required column '{col}' is missing. Please check your CSV file.")
            return pd.DataFrame()
            
    # Clean and fill NaNs
    df['MSRP'] = pd.to_numeric(df['MSRP'], errors='coerce')
    df['MSRP'].fillna(df['MSRP'].median(), inplace=True)
    df['Engine HP'] = pd.to_numeric(df['Engine HP'], errors='coerce')
    df['Engine HP'].fillna(df['Engine HP'].median(), inplace=True)
    df['Engine Cylinders'] = pd.to_numeric(df['Engine Cylinders'], errors='coerce')
    df['Engine Cylinders'].fillna(df['Engine Cylinders'].median(), inplace=True)
    df['Popularity'] = pd.to_numeric(df['Popularity'], errors='coerce')
    df['Popularity'].fillna(df['Popularity'].median(), inplace=True)
    df['Number of Doors'] = pd.to_numeric(df['Number of Doors'], errors='coerce')
    df['Number of Doors'].fillna(df['Number of Doors'].mode()[0] if not df['Number of Doors'].mode().empty else 4, inplace=True)

    df.dropna(subset=['Make', 'Model'], inplace=True)
    df.drop_duplicates(inplace=True)
    
    df['Car_Name'] = df['Make'] + ' ' + df['Model']
    df['Car_Name'] = df['Car_Name'].apply(lambda x: x.strip())
    
    # ----------------------------------------------------
    # Manually add data for brands not in the CSV
    # ----------------------------------------------------
    new_cars_data = [
        # Most Expensive Cars
        {'Make': 'Bugatti', 'Model': 'Veyron 16.4', 'Year': 2012, 'Engine Fuel Type': 'Premium Unleaded (Required)', 'Engine HP': 1001.0, 'Engine Cylinders': 16.0, 'Transmission Type': 'AUTOMATED_MANUAL', 'Driven_Wheels': 'all wheel drive', 'Number of Doors': 2.0, 'Vehicle Size': 'Compact', 'Vehicle Style': 'Coupe', 'Popularity': 600.0, 'MSRP': 2000000.0, 'Country': 'France', 'Car_Name': 'Bugatti Veyron 16.4'},
        {'Make': 'Maybach', 'Model': 'Landaulet', 'Year': 2009, 'Engine Fuel Type': 'Premium Unleaded (Required)', 'Engine HP': 604.0, 'Engine Cylinders': 12.0, 'Transmission Type': 'AUTOMATIC', 'Driven_Wheels': 'rear wheel drive', 'Number of Doors': 4.0, 'Vehicle Size': 'Large', 'Vehicle Style': 'Sedan', 'Popularity': 1000.0, 'MSRP': 1380000.0, 'Country': 'Germany', 'Car_Name': 'Maybach Landaulet'},
        {'Make': 'Rolls-Royce', 'Model': 'Phantom', 'Year': 2017, 'Engine Fuel Type': 'Premium Unleaded (Required)', 'Engine HP': 453.0, 'Engine Cylinders': 12.0, 'Transmission Type': 'AUTOMATIC', 'Driven_Wheels': 'rear wheel drive', 'Number of Doors': 4.0, 'Vehicle Size': 'Large', 'Vehicle Style': 'Sedan', 'Popularity': 86.0, 'MSRP': 417825.0, 'Country': 'UK', 'Car_Name': 'Rolls-Royce Phantom'},
        {'Make': 'Lamborghini', 'Model': 'Aventador', 'Year': 2021, 'Engine Fuel Type': 'Premium Unleaded (Required)', 'Engine HP': 730.0, 'Engine Cylinders': 12.0, 'Transmission Type': 'AUTOMATED_MANUAL', 'Driven_Wheels': 'all wheel drive', 'Number of Doors': 2.0, 'Vehicle Size': 'Compact', 'Vehicle Style': 'Convertible', 'Popularity': 673.0, 'MSRP': 420000.0, 'Country': 'Italy', 'Car_Name': 'Lamborghini Aventador'},
        {'Make': 'Bentley', 'Model': 'Mulsanne', 'Year': 2017, 'Engine Fuel Type': 'Premium Unleaded (Required)', 'Engine HP': 505.0, 'Engine Cylinders': 8.0, 'Transmission Type': 'AUTOMATIC', 'Driven_Wheels': 'rear wheel drive', 'Number of Doors': 4.0, 'Vehicle Size': 'Large', 'Vehicle Style': 'Sedan', 'Popularity': 520.0, 'MSRP': 304625.0, 'Country': 'UK', 'Car_Name': 'Bentley Mulsanne'},
        
        # Least Popular Cars
        {'Make': 'Spyker', 'Model': 'C8', 'Year': 2009, 'Engine Fuel Type': 'Premium Unleaded (Required)', 'Engine HP': 400.0, 'Engine Cylinders': 8.0, 'Transmission Type': 'MANUAL', 'Driven_Wheels': 'rear wheel drive', 'Number of Doors': 2.0, 'Vehicle Size': 'Compact', 'Vehicle Style': 'Convertible', 'Popularity': 2.0, 'MSRP': 214990.0, 'Country': 'Netherlands', 'Car_Name': 'Spyker C8'},
        {'Make': 'Genesis', 'Model': 'G80', 'Year': 2017, 'Engine Fuel Type': 'Premium Unleaded (Required)', 'Engine HP': 311.0, 'Engine Cylinders': 6.0, 'Transmission Type': 'AUTOMATIC', 'Driven_Wheels': 'rear wheel drive', 'Number of Doors': 4.0, 'Vehicle Size': 'Midsize', 'Vehicle Style': 'Sedan', 'Popularity': 500.0, 'MSRP': 41400.0, 'Country': 'South Korea', 'Car_Name': 'Genesis G80 2017'},
        {'Make': 'Alfa Romeo', 'Model': '4C', 'Year': 2017, 'Engine Fuel Type': 'Premium Unleaded (Required)', 'Engine HP': 237.0, 'Engine Cylinders': 4.0, 'Transmission Type': 'AUTOMATED_MANUAL', 'Driven_Wheels': 'rear wheel drive', 'Number of Doors': 2.0, 'Vehicle Size': 'Compact', 'Vehicle Style': 'Coupe', 'Popularity': 600.0, 'MSRP': 55900.0, 'Country': 'Italy', 'Car_Name': 'Alfa Romeo 4C'},
        {'Make': 'Maybach', 'Model': '57S', 'Year': 2009, 'Engine Fuel Type': 'Premium Unleaded (Required)', 'Engine HP': 604.0, 'Engine Cylinders': 12.0, 'Transmission Type': 'AUTOMATIC', 'Driven_Wheels': 'rear wheel drive', 'Number of Doors': 4.0, 'Vehicle Size': 'Large', 'Vehicle Style': 'Sedan', 'Popularity': 1000.0, 'MSRP': 415000.0, 'Country': 'Germany', 'Car_Name': 'Maybach 57S'},
        {'Make': 'McLaren', 'Model': '570GT', 'Year': 2017, 'Engine Fuel Type': 'Premium Unleaded (Required)', 'Engine HP': 562.0, 'Engine Cylinders': 8.0, 'Transmission Type': 'AUTOMATED_MANUAL', 'Driven_Wheels': 'rear wheel drive', 'Number of Doors': 2.0, 'Vehicle Size': 'Compact', 'Vehicle Style': 'Coupe', 'Popularity': 4.0, 'MSRP': 198950.0, 'Country': 'UK', 'Car_Name': 'McLaren 570GT'},
        
        # Cheapest Cars
        {'Make': 'Plymouth', 'Model': 'Neon', 'Year': 1999, 'Engine Fuel Type': 'Regular Unleaded', 'Engine HP': 132.0, 'Engine Cylinders': 4.0, 'Transmission Type': 'MANUAL', 'Driven_Wheels': 'front wheel drive', 'Number of Doors': 4.0, 'Vehicle Size': 'Compact', 'Vehicle Style': 'Sedan', 'Popularity': 45.0, 'MSRP': 1000.0, 'Country': 'USA', 'Car_Name': 'Plymouth Neon'},
        {'Make': 'Oldsmobile', 'Model': 'Alero', 'Year': 2004, 'Engine Fuel Type': 'Regular Unleaded', 'Engine HP': 140.0, 'Engine Cylinders': 4.0, 'Transmission Type': 'AUTOMATIC', 'Driven_Wheels': 'front wheel drive', 'Number of Doors': 4.0, 'Vehicle Size': 'Compact', 'Vehicle Style': 'Sedan', 'Popularity': 156.0, 'MSRP': 1000.0, 'Country': 'USA', 'Car_Name': 'Oldsmobile Alero'},
        {'Make': 'Suzuki', 'Model': 'Esteem', 'Year': 2001, 'Engine Fuel Type': 'Regular Unleaded', 'Engine HP': 122.0, 'Engine Cylinders': 4.0, 'Transmission Type': 'AUTOMATIC', 'Driven_Wheels': 'front wheel drive', 'Number of Doors': 4.0, 'Vehicle Size': 'Compact', 'Vehicle Style': 'Sedan', 'Popularity': 481.0, 'MSRP': 2000.0, 'Country': 'Japan', 'Car_Name': 'Suzuki Esteem'},
        {'Make': 'Scion', 'Model': 'xD', 'Year': 2014, 'Engine Fuel Type': 'Regular Unleaded', 'Engine HP': 128.0, 'Engine Cylinders': 4.0, 'Transmission Type': 'AUTOMATIC', 'Driven_Wheels': 'front wheel drive', 'Number of Doors': 4.0, 'Vehicle Size': 'Compact', 'Vehicle Style': 'Hatchback', 'Popularity': 1000.0, 'MSRP': 16500.0, 'Country': 'Japan', 'Car_Name': 'Scion xD'},
        {'Make': 'Pontiac', 'Model': 'Vibe', 'Year': 2009, 'Engine Fuel Type': 'Regular Unleaded', 'Engine HP': 158.0, 'Engine Cylinders': 4.0, 'Transmission Type': 'AUTOMATIC', 'Driven_Wheels': 'front wheel drive', 'Number of Doors': 4.0, 'Vehicle Size': 'Compact', 'Vehicle Style': 'Wagon', 'Popularity': 210.0, 'MSRP': 15800.0, 'Country': 'USA', 'Car_Name': 'Pontiac Vibe'}
    ]
    
    new_cars_df = pd.DataFrame(new_cars_data)
    df = pd.concat([df, new_cars_df], ignore_index=True)
    
    # ----------------------------------------------------
    # NEW: Filter to a smaller random sample for performance
    # ----------------------------------------------------
    if len(df) > 5000:
        df = df.sample(n=5000, random_state=42).reset_index(drop=True)
    
    return df

st.markdown('<div class="header"><h1>Car Data Dashboard</h1><p>Analyze, visualize, and find your dream car.</p></div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## Navigation")
    # Add user's logo placeholder
    st.markdown('<div style="text-align: center;">', unsafe_allow_html=True)
    if os.path.exists(USER_LOGO_PNG):
        st.image(USER_LOGO_PNG, width=200, caption="ENG / BADR")
    else:
        st.info("💡 Place your logo as 'my_logo.png' in the 'images' folder.")
    st.markdown("</div>", unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    st.markdown("---")
    # New spinning car element
    st.markdown("<p style='font-size:12px;color:#9ec9ff;'>This app is built by Eng/Badr using Streamlit, Python, and Plotly.</p>", unsafe_allow_html=True)

df = load_and_prepare_data(uploaded_file)

if df is None:
    st.info("Please upload a CSV file to get started.")
elif df.empty:
    st.error("The uploaded CSV file could not be processed. Please check its format.")
else:
    page = st.sidebar.radio("Go to", ["Data & About","Home", "Visualizations", "Find My Dream Car", "Search Brands"], index=0)

    # -------------------------
    # Page 1: Home
    # -------------------------
    def page_home():
        st.markdown("<div class='card'><h2>Welcome to the PRO Car Dashboard 🚗</h2><p class='caption'>This is your advanced tool for car data analysis. Navigate through the sidebar to explore.</p></div>", unsafe_allow_html=True)
        st.write("")
        if df.empty: return
        
           # -------------------------
        # Key Performance Indicators (KPIs)
        # -------------------------
        st.subheader("Dashboard Summary")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total_cars = len(df)
            st.metric(label="Total Cars", value=f"{total_cars:,}")
            
        with col2:
            avg_price = df['MSRP'].mean()
            st.metric(label="Avg. Price (MSRP)", value=f"${avg_price:,.0f}")

        with col3:
            top_brand = df['Make'].mode()[0]
            st.metric(label="Most Common Brand", value=top_brand)
            
        with col4:
            top_style = df['Vehicle Style'].mode()[0]
            st.metric(label="Most Common Style", value=top_style)

        st.markdown("---")
            # -------------------------
        # Quick Charts
        # -------------------------
        st.subheader("Quick Insights")
        
        col_chart1, col_chart2 = st.columns(2)

        with col_chart1:
            # Top 10 Most Common Makes
            make_counts = df['Make'].value_counts().head(10)
            fig_makes = px.bar(make_counts, x=make_counts.values, y=make_counts.index, 
                            orientation='h', title='Top 10 Car Makes', template='plotly_dark')
            fig_makes.update_layout(xaxis_title='Number of Cars', yaxis_title='Make', showlegend=False)
            st.plotly_chart(fig_makes, use_container_width=True)

        with col_chart2:
            # Distribution of Vehicle Styles
            style_counts = df['Vehicle Style'].value_counts()
            fig_styles = px.pie(names=style_counts.index, values=style_counts.values,
                                title='Distribution of Vehicle Styles', template='plotly_dark')
            st.plotly_chart(fig_styles, use_container_width=True)

        st.markdown("---")
        # New: Most expensive car section
        st.markdown("---")
        st.subheader("The Single Most Expensive Car 👑")
        most_expensive_car = df.nlargest(1, "MSRP").iloc[0]
        
        col_img, col_info = st.columns([1,2])
        with col_img:
            img_path = CAR_IMAGE_PATHS.get(most_expensive_car['Car_Name'], CAR_IMAGE_PATHS.get(most_expensive_car['Make'], CAR_IMAGE_PATHS['Unknown']))
            if not os.path.exists(img_path):
                img_path = CAR_IMAGE_PATHS['Unknown']
            # Wrapped in a markdown div for the hover effect
            st.markdown(f"<div class='hover-lift'>", unsafe_allow_html=True)
            st.image(img_path, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with col_info:
            st.markdown(f"### {most_expensive_car['Car_Name']}")
            st.markdown(f"**Price:** <span style='color: #03ffc4; font-size: 24px;'>${int(most_expensive_car['MSRP']):,}</span>", unsafe_allow_html=True)
            st.write(f"**Year:** {int(most_expensive_car['Year'])}")
            st.write(f"**Engine HP:** {int(most_expensive_car['Engine HP'])}")
        
        st.markdown("---")
        
        st.markdown("---")
        
        # New: Top 5 Brands by Popularity (Based on User's list)
        st.subheader("Top 5 Brands by Popularity")
        top5_makes = ['Ford', 'Chevrolet', 'Toyota', 'BMW', 'Nissan']
        
        cols = st.columns(5)
        for i, make in enumerate(top5_makes):
            with cols[i]:
                # Using local image path
                img_path = CAR_IMAGE_PATHS.get(make, CAR_IMAGE_PATHS['Unknown'])
                # Check if file exists before displaying
                if not os.path.exists(img_path):
                    st.warning(f"Image for {make} not found.")
                    img_path = CAR_IMAGE_PATHS['Unknown']
                st.image(img_path, use_container_width=True)


        # New: Top 5 countries section (Based on User's list)
        st.markdown("---")
        st.subheader("Top 5 Manufacturing Countries")
        top_countries = ['USA', 'Japan', 'Germany', 'South Korea', 'Sweden']
        
        cols = st.columns(5)
        for i, country in enumerate(top_countries):
            with cols[i]:
                img_path = COUNTRY_IMAGE_PATHS.get(country, CAR_IMAGE_PATHS['Unknown'])
                if not os.path.exists(img_path):
                    st.warning(f"Image for {country} not found.")
                    img_path = CAR_IMAGE_PATHS['Unknown']
                st.image(img_path, use_container_width=True)
                
        st.markdown("---")

        st.markdown("### Top & Lowest Priced Cars")
        
        # New: Get top 5 unique models by MSRP
        top5_expensive = df.nlargest(5, "MSRP").reset_index(drop=True)
        # New: Get lowest 5 unique models by MSRP
        low5_cheap = df.nsmallest(5, "MSRP").reset_index(drop=True)


        exp_cols = st.columns(5)
        for i, row in top5_expensive.iterrows():
            with exp_cols[i]:
                st.markdown(f"<div class='card expensive-card'>", unsafe_allow_html=True)
                # Using local image path
                img_path = CAR_IMAGE_PATHS.get(row['Car_Name'], CAR_IMAGE_PATHS.get(row['Make'], CAR_IMAGE_PATHS['Unknown']))
                if not os.path.exists(img_path):
                    img_path = CAR_IMAGE_PATHS['Unknown']
                st.image(img_path, use_container_width=True)
                st.markdown(f"**{row['Car_Name']}**<br>${int(row['MSRP']):,}", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

                
        st.markdown("<p style='text-align:center;'>... and the cheapest</p>", unsafe_allow_html=True)

        cheap_cols = st.columns(5)
        for i, row in low5_cheap.iterrows():
            with cheap_cols[i]:
                st.markdown(f"<div class='card cheapest-card'>", unsafe_allow_html=True)
                # Using local image path
                img_path = CAR_IMAGE_PATHS.get(row['Car_Name'], CAR_IMAGE_PATHS.get(row['Make'], CAR_IMAGE_PATHS['Unknown']))
                if not os.path.exists(img_path):
                    img_path = CAR_IMAGE_PATHS['Unknown']
                st.image(img_path, use_container_width=True)
                st.markdown(f"**{row['Car_Name']}**<br>${int(row['MSRP']):,}", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)
                
 
        # # NEW: Scrolling sections with cards and images
        # st.markdown("---")
        # st.subheader("Expensive & Cheapest Cars in Motion")

        # st.markdown("### Top 5 Expensive Cars (in motion)")
        # exp_cars_to_show = df.nlargest(5, "MSRP").reset_index(drop=True)
        # st.markdown("<div class='scrolling-container'><div class='scrolling-wrapper'>", unsafe_allow_html=True)
        # for i, row in exp_cars_to_show.iterrows():
        #     img_path = CAR_IMAGE_PATHS.get(row['Car_Name'], CAR_IMAGE_PATHS.get(row['Make'], CAR_IMAGE_PATHS['Unknown']))
        #     if not os.path.exists(img_path):
        #         img_path = CAR_IMAGE_PATHS['Unknown']
        #     st.markdown(f"""
        #         <div class="scrolling-item expensive-card">
        #             <img src="{img_path}" alt="{row['Car_Name']}">
        #             <h5>{row['Car_Name']}</h5>
        #             <p>${int(row['MSRP']):,}</p>
        #         </div>
        #     """, unsafe_allow_html=True)
        # st.markdown("</div></div>", unsafe_allow_html=True)

        # st.markdown("### Top 5 Cheapest Cars (in motion)")
        # cheap_cars_to_show = df.nsmallest(5, "MSRP").reset_index(drop=True)
        # st.markdown("<div class='scrolling-container'><div class='scrolling-wrapper'>", unsafe_allow_html=True)
        # for i, row in cheap_cars_to_show.iterrows():
        #     img_path = CAR_IMAGE_PATHS.get(row['Car_Name'], CAR_IMAGE_PATHS.get(row['Make'], CAR_IMAGE_PATHS['Unknown']))
        #     if not os.path.exists(img_path):
        #         img_path = CAR_IMAGE_PATHS['Unknown']
        #     st.markdown(f"""
        #         <div class="scrolling-item cheapest-card">
        #             <img src="{img_path}" alt="{row['Car_Name']}">
        #             <h5>{row['Car_Name']}</h5>
        #             <p>${int(row['MSRP']):,}</p>
        #         </div>
        #     """, unsafe_allow_html=True)
        # st.markdown("</div></div>", unsafe_allow_html=True)


    # -------------------------
    # Page 2: Visualizations
    # -------------------------
    def page_visualizations():
        st.markdown("<div class='card'><h2>Visualizations</h2><p class='caption'>Explore over 20 professional visualizations organized by category.</p></div>", unsafe_allow_html=True)
        if df.empty: return
        
        vis_tabs = st.tabs([
            "Price & HP", "Distribution", "Brand & Style", "Correlation", "Time-Series", "Other Insights", "New Lists","Feature & Price"
        ])

        with vis_tabs[0]:
            st.subheader("Price & Horsepower Insights")
            c1, c2 = st.columns(2)
            with c1:
                fig1 = px.scatter(df.sample(min(len(df), 2000)), x="Engine HP", y="MSRP", color="Make", hover_name="Car_Name", template="plotly_dark", title="MSRP vs. Engine Horsepower")
                fig1.update_layout(height=400)
                st.plotly_chart(fig1, use_container_width=True)
            with c2:
                fig2 = px.bar(df.groupby('Make')['MSRP'].mean().nlargest(20).reset_index(), x='Make', y='MSRP', template="plotly_dark", title="Average MSRP per Brand (Top 20)")
                fig2.update_layout(height=400)
                st.plotly_chart(fig2, use_container_width=True)
                
            # إضافة رسم المقارنة بين أغلى وأرخص 5 سيارات
            st.markdown("### Top 5 Most Expensive vs. Lowest 5 Cheapest Cars")
            top5_expensive = df.nlargest(5, "MSRP").reset_index(drop=True)
            lowest5_cheap = df.nsmallest(5, "MSRP").reset_index(drop=True)
            
            fig_price_comp = make_subplots(rows=1, cols=2, subplot_titles=("Top 5 Cars by Price", "Lowest 5 Cars by Price"))
            
            # Use customdata to show Make, Model, and Price in the text label
            top_hover_text = [f"{row['Make']} {row['Model']}<br>${int(row['MSRP']):,}" for _, row in top5_expensive.iterrows()]
            fig_price_comp.add_trace(go.Bar(x=top5_expensive["Model"], y=top5_expensive["MSRP"], marker_color="crimson", name="Top 5 Expensive", text=top_hover_text, textposition="outside"), row=1, col=1)
            
            lowest_hover_text = [f"{row['Make']} {row['Model']}<br>${int(row['MSRP']):,}" for _, row in lowest5_cheap.iterrows()]
            fig_price_comp.add_trace(go.Bar(x=lowest5_cheap["Model"], y=lowest5_cheap["MSRP"], marker_color="royalblue", name="Lowest 5 Cheap", text=lowest_hover_text, textposition="outside"), row=1, col=2)
            
            fig_price_comp.update_layout(title="Top 5 Most Expensive vs Lowest 5 Cheapest Cars", template="plotly_dark", showlegend=False, height=400)
            st.plotly_chart(fig_price_comp, use_container_width=True)
            
            # NEW: الرسم البياني الجديد لأغلى 10 سيارات
            st.markdown("---")
            st.subheader("Top 10 Most Expensive Cars in the Dataset")
            top10_expensive = df.nlargest(10, 'MSRP').sort_values('MSRP')
            fig_top_expensive = px.bar(
                top10_expensive,
                x='MSRP',
                y='Car_Name',
                color='Engine HP',
                orientation='h',
                title='Top 10 Most Expensive Cars',
                template='plotly_dark',
                color_continuous_scale=px.colors.sequential.Inferno,
                hover_data={'MSRP': ':,', 'Engine HP': True}
            )
            fig_top_expensive.update_layout(height=500)
            st.plotly_chart(fig_top_expensive, use_container_width=True)

        with vis_tabs[1]:
            st.subheader("Data Distributions")
            c1, c2 = st.columns(2)
            with c1:
                fig3 = px.histogram(df, x="MSRP", nbins=50, template="plotly_dark", title="MSRP Distribution")
                fig3.update_layout(height=400)
                st.plotly_chart(fig3, use_container_width=True)
            with c2:
                fig4 = px.histogram(df, x="Engine HP", nbins=50, template="plotly_dark", title="Engine HP Distribution")
                fig4.update_layout(height=400)
                st.plotly_chart(fig4, use_container_width=True)
            c3, c4 = st.columns(2)
            with c3:
                fig5 = px.box(df, x="Engine Fuel Type", y="MSRP", template="plotly_dark", title="MSRP by Fuel Type")
                fig5.update_layout(height=400)
                st.plotly_chart(fig5, use_container_width=True)
            with c4:
                fig6 = px.box(df, x="Vehicle Size", y="MSRP", template="plotly_dark", title="MSRP by Vehicle Size")
                fig6.update_layout(height=400)
                st.plotly_chart(fig6, use_container_width=True)
                
            # NEW: Donut Chart with shadow for Fuel Type
            if "Engine Fuel Type" in df.columns:
                st.markdown("<div class='pie-chart-container'>", unsafe_allow_html=True)
                st.markdown("### Fuel Type Distribution")
                fuel_counts = df["Engine Fuel Type"].value_counts().reset_index()
                fuel_counts.columns = ["Engine Fuel Type","Count"]
                
                fig_fuel_pie = px.pie(
                    fuel_counts,
                    names="Engine Fuel Type",
                    values="Count",
                    title="Fuel Type Distribution",
                    template="plotly_dark",
                    color_discrete_sequence=px.colors.qualitative.Pastel,
                    hole=0.45  # هذا يجعلها Donut chart
                )
                fig_fuel_pie.update_traces(
                    textinfo='percent+label',
                    pull=[0.05]*len(fuel_counts),
                    marker=dict(line=dict(color='#0c1b3b', width=1)),
                    hovertemplate="%{label}<br>Count: %{value}<br>Percent: %{percent}<extra></extra>"
                )
                fig_fuel_pie.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    margin=dict(t=50, b=20, l=10, r=10),
                    title_font_size=20,
                    height=400
                )
                st.plotly_chart(fig_fuel_pie, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)
            
            # NEW: Donut Chart with shadow for Transmission Type
            if "Transmission Type" in df.columns:
                st.markdown("<div class='pie-chart-container'>", unsafe_allow_html=True)
                st.markdown("### Transmission Type Distribution")
                trans_counts = df["Transmission Type"].value_counts().reset_index()
                trans_counts.columns = ["Transmission Type", "Count"]

                fig_trans_pie = px.pie(
                    trans_counts,
                    names="Transmission Type",
                    values="Count",
                    title="Transmission Type Distribution",
                    template="plotly_dark",
                    color_discrete_sequence=px.colors.qualitative.Plotly,
                    hole=0.45
                )
                fig_trans_pie.update_traces(
                    textinfo='percent+label',
                    pull=[0.05] * len(trans_counts),
                    marker=dict(line=dict(color='#0c1b3b', width=1)),
                    hovertemplate="%{label}<br>Count: %{value}<br>Percent: %{percent}<extra></extra>"
                )
                fig_trans_pie.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    margin=dict(t=50, b=20, l=10, r=10),
                    title_font_size=20,
                    height=400
                )
                st.plotly_chart(fig_trans_pie, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)
                
            # NEW: Donut Chart with shadow for Number of Doors
            if "Number of Doors" in df.columns:
                st.markdown("<div class='pie-chart-container'>", unsafe_allow_html=True)
                st.markdown("### Number of Doors Distribution")
                doors_counts = df["Number of Doors"].value_counts().reset_index()
                doors_counts.columns = ["Number of Doors", "Count"]

                fig_doors_pie = px.pie(
                    doors_counts,
                    names="Number of Doors",
                    values="Count",
                    title="Number of Doors Distribution",
                    template="plotly_dark",
                    color_discrete_sequence=px.colors.qualitative.Vivid,
                    hole=0.45
                )
                fig_doors_pie.update_traces(
                    textinfo='percent+label',
                    pull=[0.05] * len(doors_counts),
                    marker=dict(line=dict(color='#0c1b3b', width=1)),
                    hovertemplate="%{label}<br>Count: %{value}<br>Percent: %{percent}<extra></extra>"
                )
                fig_doors_pie.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    margin=dict(t=50, b=20, l=10, r=10),
                    title_font_size=20,
                    height=400
                )
                st.plotly_chart(fig_doors_pie, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)


        with vis_tabs[2]:
            st.subheader("Brand & Style Analysis")
            c1, c2 = st.columns(2)
            with c1:
                fig7 = px.bar(df['Make'].value_counts().head(20).reset_index(name='Count').rename(columns={'index':'Make'}), x='Make', y='Count', template="plotly_dark", title="Car Counts per Brand (Top 20)")
                fig7.update_layout(height=400)
                st.plotly_chart(fig7, use_container_width=True)
            with c2:
                fig8 = px.sunburst(df, path=['Make', 'Vehicle Style'], values='Popularity', template="plotly_dark", title="Popularity Hierarchy (Make -> Style)")
                fig8.update_layout(height=400)
                st.plotly_chart(fig8, use_container_width=True)
                
            # إضافة Treemap من الكود الخاص بك
            st.markdown("### Car Hierarchy: Year → Make → Model")
            if "Car_Name" not in df.columns:
                df["Car_Name"] = df["Make"].astype(str) + " " + df["Model"].astype(str)
            fig_treemap = px.treemap(
                df,
                path=["Year", "Make", "Car_Name"],
                values="Popularity",
                color="MSRP",
                color_continuous_scale=px.colors.sequential.Plasma,
                title="📊 Car Distribution by Year → Make → Model",
                hover_data={"MSRP": True, "Popularity": True, "Engine HP": True}
            )
            fig_treemap.update_layout(template="plotly_dark", margin=dict(t=60, l=25, r=25, b=25), height=400)
            st.plotly_chart(fig_treemap, use_container_width=True)
            
            # New plot: Top Brands Popularity over the Years
            st.markdown("---")
            st.subheader("Top Brands Popularity over the Years")
            top_makes_pop = df.groupby('Make')['Popularity'].mean().nlargest(5).index.tolist()
            filtered_df_pop = df[df['Make'].isin(top_makes_pop)]
            
            fig_pop_trend = px.line(
                filtered_df_pop.groupby(['Make', 'Year'])['Popularity'].mean().reset_index(),
                x='Year',
                y='Popularity',
                color='Make',
                title='Average Popularity of Top Brands by Year',
                markers=True,
                template="plotly_dark"
            )
            fig_pop_trend.update_layout(height=400)
            st.plotly_chart(fig_pop_trend, use_container_width=True)

            # New: Grouped Bar Chart for Top 5 Brands and their Models Popularity
            st.markdown("---")
            st.subheader("Top 5 Brands & Their Models by Popularity")
            
            top_5_makes_df = df[df['Make'].isin(top_makes_pop)]
            model_pop_df = top_5_makes_df.groupby(['Make', 'Model'])['Popularity'].mean().reset_index()
            
            fig_model_pop = px.bar(
                model_pop_df.sort_values(['Make', 'Popularity'], ascending=[True, False]),
                x='Make',
                y='Popularity',
                color='Model',
                title='Popularity of Models within Top 5 Brands',
                template='plotly_dark'
            )
            fig_model_pop.update_layout(barmode='group', height=400)
            st.plotly_chart(fig_model_pop, use_container_width=True)
            
            # New section: Top 5 Brands Analysis
            st.markdown("---")
            st.subheader("Detailed Analysis for Top 5 Brands")
            
            # Get the top 5 most popular makes to plot
            top_makes = df.groupby('Make')['Popularity'].mean().nlargest(5).index.tolist()
            
            for make in top_makes:
                with st.expander(f"Analysis for **{make}**"):
                    brand_df = df[df['Make'] == make]
                    fig_brand = px.scatter(
                        brand_df,
                        x='Year',
                        y='MSRP',
                        size='Popularity',
                        color='Model',
                        hover_data=['Engine HP', 'Engine Cylinders'],
                        title=f'MSRP & Popularity Trends for {make} Models Over Time',
                        template="plotly_dark"
                    )
                    fig_brand.update_layout(height=400)
                    st.plotly_chart(fig_brand, use_container_width=True)


        with vis_tabs[3]:
            st.subheader("Correlation Analysis")
            # إضافة Correlation Matrix من الكود الخاص بك بشكل احترافي
            st.markdown("### Correlation Matrix of Numeric Features")
            numeric_cols = [c for c in ["Year", "Engine HP", "Engine Cylinders", "Popularity", "MSRP"] if c in df.columns]
            if numeric_cols:
                corr = df[numeric_cols].corr()
                fig_corr = px.imshow(
                    corr,
                    text_auto=True,
                    zmin=-1, zmax=1,
                    color_continuous_scale="RdBu_r", # استخدام مقياس لوني احترافي
                    origin="lower",
                    title="Correlation Matrix (Numeric features)",
                    template="plotly_dark"
                )
                fig_corr.update_layout(width=700, height=400, title_font=dict(size=18))
                st.plotly_chart(fig_corr, use_container_width=True)
                
            fig11 = px.scatter(df.sample(min(len(df), 2000)), x="Popularity", y="MSRP", color="Vehicle Style", hover_name="Car_Name", template="plotly_dark", title="Popularity vs. MSRP")
            fig11.update_layout(height=400)
            st.plotly_chart(fig11, use_container_width=True)
            
            # NEW: Correlation plot between price and cylinders
            st.markdown("---")
            st.subheader("MSRP vs. Engine Cylinders")
            fig_cyl_scatter = px.scatter(
                df.sample(min(len(df), 1000)),
                x="Engine Cylinders",
                y="MSRP",
                color="Make",
                hover_name="Car_Name",
                title="MSRP vs. Engine Cylinders (Sampled Data)",
                template="plotly_dark"
            )
            st.plotly_chart(fig_cyl_scatter, use_container_width=True)

        with vis_tabs[4]:
            st.subheader("Time-Series Trends")
            c1, c2 = st.columns(2)
            with c1:
                avg_price_year = df.groupby('Year')['MSRP'].mean().reset_index()
                fig12 = px.line(avg_price_year, x='Year', y='MSRP', markers=True, template="plotly_dark", title="Average MSRP Over Time")
                fig12.update_layout(height=400)
                st.plotly_chart(fig12, use_container_width=True)
            with c2:
                count_year = df.groupby('Year').size().reset_index(name='Count')
                fig13 = px.line(count_year, x='Year', y='Count', markers=True, template="plotly_dark", title="Number of Cars per Year")
                fig13.update_layout(height=400)
                st.plotly_chart(fig13, use_container_width=True)
                
            # إضافة رسم تطور أنواع النواقل عبر السنين بشكل احترافي
            if "Transmission Type" in df.columns and "Year" in df.columns:
                st.markdown("### Transmission Types over Years")
                trans_year = df.dropna(subset=["Year","Transmission Type"]).groupby(["Year","Transmission Type"]).size().reset_index(name="count")
                fig_trans_line = px.line(
                    trans_year,
                    x="Year",
                    y="count",
                    markers=True,
                    color="Transmission Type",
                    title="Transmission Types over Years (count)",
                    template="plotly_dark"
                )
                fig_trans_line.update_traces(mode='markers+lines')
                fig_trans_line.update_layout(yaxis_title="Count", xaxis_title="Year", height=400)
                st.plotly_chart(fig_trans_line, use_container_width=True)
                
            # New plot: Vehicle Style Popularity over Years
            if 'Vehicle Style' in df.columns and 'Year' in df.columns:
                st.markdown("### Vehicle Styles Evolution Over Time")
                style_year = df.groupby(['Year', 'Vehicle Style']).size().reset_index(name='Count')
                fig_style_trend = px.area(
                    style_year,
                    x='Year',
                    y='Count',
                    color='Vehicle Style',
                    title='Count of Vehicle Styles by Year',
                    template="plotly_dark"
                )
                fig_style_trend.update_layout(height=400)
                st.plotly_chart(fig_style_trend, use_container_width=True)
        
        with vis_tabs[5]:
            st.subheader("Other Key Insights")
            
            def plot_country_globe(df):
                """
                Creates an interactive globe map showing car brands by country.
                """
                st.markdown("### Car Brands by Country of Origin")
                
                # Group data by country and count the number of brands/models
                country_counts = df['Country'].value_counts().reset_index()
                country_counts.columns = ['Country', 'Count']
                
                # Create the interactive globe map using Plotly
                fig = px.scatter_geo(
                    country_counts,
                    locations="Country",
                    locationmode='country names', # A key parameter to plot by country name
                    color="Count",
                    hover_name="Country",
                    size="Count",
                    projection="natural earth", # A great projection that shows a globe-like view
                    template="plotly_dark",
                    color_continuous_scale=px.colors.sequential.Viridis,
                    title="Distribution of Car Brands by Country of Origin"
                )
            
                # Customize the map's appearance using update_geos
                fig.update_geos(
                    showocean=True, oceancolor="rgb(15,30,55)",
                    showland=True, landcolor="rgb(20,40,70)",
                    showcountries=True, countrycolor="rgb(50,80,120)",
                    showcoastlines=True, coastlinecolor="rgb(50,80,120)",
                    bgcolor="rgb(15,30,55)",
                    showframe=False,
                    subunitcolor='rgb(150,150,150)'
                )
                
                # Update the overall layout
                fig.update_layout(
                    geo=dict(
                        scope='world',
                        projection_type='natural earth',
                        lataxis_showgrid=True,
                        lonaxis_showgrid=True,
                    ),
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)

            if "Country" in df.columns:
                plot_country_globe(df)
            else:
                st.warning("Country data is missing from the CSV file. Globe map cannot be generated.")
            
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("<div class='pie-chart-container'>", unsafe_allow_html=True)
                fig14 = px.pie(df, names='Driven_Wheels', title='Driven Wheels Distribution', template="plotly_dark", hole=0.45)
                fig14.update_traces(marker=dict(line=dict(color='#0c1b3b', width=1)))
                fig14.update_layout(height=400)
                st.plotly_chart(fig14, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)
            with c2:
                # هذا الرسم تم تحسينه بالفعل في التاب الثاني، سنعيد استخدامه هنا بشكل احترافي
                if "Transmission Type" in df.columns:
                    st.markdown("<div class='pie-chart-container'>", unsafe_allow_html=True)
                    fig15 = px.pie(df, names='Transmission Type', title='Transmission Type Distribution', template="plotly_dark", hole=0.45)
                    fig15.update_traces(marker=dict(line=dict(color='#0c1b3b', width=1)))
                    fig15.update_layout(height=400)
                    st.plotly_chart(fig15, use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)
            
            # New "Value for Money" plot
            df['Power_to_Price'] = df['Engine HP'] / df['MSRP']
            top_value = df.sort_values('Power_to_Price', ascending=False).head(20).sort_values('Power_to_Price')
            fig16 = px.bar(top_value, x='Power_to_Price', y='Car_Name', orientation='h', template="plotly_dark", title="Top 20 'Value for Money' Cars (HP per $)")
            fig16.update_layout(height=400)
            st.plotly_chart(fig16, use_container_width=True)
            
            # إضافة رسم السعر حسب عدد الأسطوانات بشكل احترافي
            if "Engine Cylinders" in df.columns and "MSRP" in df.columns:
                st.markdown("### Median MSRP by Engine Cylinders")
                cyl_price = df.groupby("Engine Cylinders")["MSRP"].median().reset_index().dropna()
                try:
                    cyl_price["Engine Cylinders"] = cyl_price["Engine Cylinders"].astype(int)
                except:
                    pass
                fig_cyl_bar = px.bar(
                    cyl_price.sort_values("Engine Cylinders"),
                    x="Engine Cylinders",
                    y="MSRP",
                    text=cyl_price["MSRP"].apply(lambda x: f"${x:,.0f}"), # تنسيق النص
                    title="Median MSRP by Engine Cylinders",
                    template="plotly_dark",
                    color="MSRP",
                    color_continuous_scale="Cividis"
                )
                fig_cyl_bar.update_traces(textposition="outside")
                fig_cyl_bar.update_layout(xaxis_title="Engine Cylinders", yaxis_title="Median MSRP", height=400)
                st.plotly_chart(fig_cyl_bar, use_container_width=True)
                
            # إضافة رسم الشركات حسب البلد بشكل احترافي
            if "Country" in df.columns:
                st.markdown("### Top 10 Countries by Count (color = avg MSRP)")
                country_stats = df.groupby("Country").agg(count=("Model","size"), avg_price=("MSRP","mean")).reset_index().sort_values("count", ascending=False).head(10)
                fig_country_bar = px.bar(
                    country_stats,
                    x="Country",
                    y="count",
                    color="avg_price",
                    color_continuous_scale="Viridis",
                    title="Top 10 Countries by Cars",
                    template="plotly_dark",
                    hover_data={"count":True, "avg_price":':,.0f'}
                )
                fig_country_bar.update_layout(xaxis_title="Country", yaxis_title="Count of records", height=400)
                st.plotly_chart(fig_country_bar, use_container_width=True)
                                        # New: Add a small viz here
                st.subheader("Quick Insight: Countries with Least Cars")
                least_countries_list = ['UK', 'Italy', 'France', 'Netherlands']
                country_counts = df[df['Country'].isin(least_countries_list)]['Country'].value_counts().reset_index()
                country_counts.columns = ['Country', 'Count']
                fig_least_countries = px.bar(
                    country_counts.sort_values('Count'),
                    x='Country',
                    y='Count',
                    color='Count',
                    title='Count of Cars for Least Represented Countries',
                    template='plotly_dark',
                    height=300
                )
                st.plotly_chart(fig_least_countries, use_container_width=True)
        # NEW: New Lists Tab
        with vis_tabs[6]:
            st.subheader("Custom Lists & Advanced Insights")
            
            # New: Least Popular Brands
            st.markdown("---")
            st.subheader("Least Popular Brands")
            least_popular_brands = ['Spyker', 'Genesis', 'Alfa Romeo', 'Maybach', 'McLaren']
            filtered_df = df[df['Make'].isin(least_popular_brands)]
            fig_least_popular = px.bar(
                filtered_df.groupby('Make')['Popularity'].mean().sort_values().reset_index(),
                x='Make',
                y='Popularity',
                title='Average Popularity of Least Popular Brands',
                template='plotly_dark'
            )
            st.plotly_chart(fig_least_popular, use_container_width=True)
            
            # New: Cheapest Cars
            st.markdown("---")
            st.subheader("Cheapest Cars by User List")
            cheapest_cars_list = ['Plymouth Neon', 'Oldsmobile Alero', 'Suzuki Esteem', 'Scion xD', 'Pontiac Vibe']
            filtered_df = df[df['Car_Name'].isin(cheapest_cars_list)]
            fig_cheapest = px.bar(
                filtered_df.sort_values('MSRP'),
                x='Car_Name',
                y='MSRP',
                color='MSRP',
                title='MSRP of Cheapest Cars',
                template='plotly_dark'
            )
            st.plotly_chart(fig_cheapest, use_container_width=True)

            # New: Brands with Most Models
            st.markdown("---")
            st.subheader("Brands with the Most Models in the Market")
            most_models = df.groupby('Make')['Model'].nunique().sort_values(ascending=False).head(10).reset_index()
            fig_most_models = px.bar(
                most_models.sort_values('Model', ascending=True),
                x='Model',
                y='Make',
                orientation='h',
                title='Top 10 Brands by Number of Unique Models',
                template='plotly_dark'
            )
            st.plotly_chart(fig_most_models, use_container_width=True)
            
            # New: Newest and most/least popular cars
            st.markdown("---")
            st.subheader("Newest Cars (2017) by Popularity")
            newest_popular_list = ['Ford C-Max Hybrid 2017', 'Ford Edge 2017']
            newest_unpopular_list = ['Genesis G80 2017', 'Lincoln Continental 2017']

            newest_df = df[df['Year'] == 2017]
            popular_2017 = newest_df[newest_df['Car_Name'].isin(newest_popular_list)]
            unpopular_2017 = newest_df[newest_df['Car_Name'].isin(newest_unpopular_list)]

            combined_df = pd.concat([popular_2017, unpopular_2017]).sort_values('Popularity')
            fig_newest = px.bar(
                combined_df,
                x='Car_Name',
                y='Popularity',
                color='Popularity',
                title='Popularity of Newest Cars (2017)',
                template='plotly_dark'
            )
            st.plotly_chart(fig_newest, use_container_width=True)

            # New: Top 5 most powerful cars by HP
            st.markdown("---")
            st.subheader("Top 5 Most Powerful Cars by HP")
            top_hp_cars = df.nlargest(5, 'Engine HP').sort_values('Engine HP')
            fig_top_hp = px.bar(
                top_hp_cars,
                x='Engine HP',
                y='Car_Name',
                color='MSRP',
                orientation='h',
                title='Top 5 Most Powerful Cars (by HP)',
                template='plotly_dark',
                color_continuous_scale=px.colors.sequential.Sunset
            )
            st.plotly_chart(fig_top_hp, use_container_width=True)

            # New: Average Price by Number of Doors
            st.markdown("---")
            st.subheader("Average Price by Number of Doors")
            doors_price = df.groupby('Number of Doors')['MSRP'].mean().reset_index()
            fig_doors_price = px.bar(
                doors_price.sort_values('Number of Doors'),
                x='Number of Doors',
                y='MSRP',
                title='Average MSRP by Number of Doors',
                template='plotly_dark'
            )
            st.plotly_chart(fig_doors_price, use_container_width=True)
                        # NEW: Visualization on Home page
            st.markdown("---")
            st.subheader("Top 10 Most Expensive Cars in Each Country")
            
            # Group by country and get the highest MSRP car in each
            top_cars_by_country = df.loc[df.groupby('Country')['MSRP'].idxmax()]
            top_10_countries = top_cars_by_country.nlargest(10, 'MSRP')
            
            fig_country_cars = px.bar(
                top_10_countries.sort_values('MSRP'),
                x='MSRP',
                y='Country',
                color='MSRP',
                orientation='h',
                hover_name='Car_Name',
                title='Highest MSRP Car in Top 10 Countries',
                template="plotly_dark",
                color_continuous_scale=px.colors.sequential.Plasma
            )
            st.plotly_chart(fig_country_cars, use_container_width=True)
        with vis_tabs[7]:
            st.subheader("Compare Any Feature with Price (MSRP)")
            st.markdown("Select a feature from the dropdown menu to see its relationship with the car's price.")
            
            # List of features to compare with price. Excludes unnecessary columns.
            feature_options = [
                "Engine HP", "Engine Cylinders", "Popularity", "Year",
                "Vehicle Style", "Transmission Type", "Engine Fuel Type", "Driven_Wheels", "Make"
            ]
            
            selected_feature = st.selectbox(
                "Select a Feature to Compare:",
                options=[f for f in feature_options if f in df.columns]
            )
            
            if selected_feature and selected_feature in df.columns:
                
                # Check if the feature is numeric or categorical
                if pd.api.types.is_numeric_dtype(df[selected_feature]):
                    # Scatter plot for numeric features
                    fig_scatter = px.scatter(
                        df.sample(min(len(df), 2000)), # Sample to improve performance on large datasets
                        x=selected_feature,
                        y="MSRP",
                        color="Make",
                        hover_data=["Car_Name"],
                        title=f"MSRP vs. {selected_feature}",
                        template="plotly_dark"
                    )
                    fig_scatter.update_layout(height=500)
                    st.plotly_chart(fig_scatter, use_container_width=True)
                    
                else:
                    # Box plot for categorical features
                    fig_box = px.box(
                        df.sample(min(len(df), 2000)),
                        x=selected_feature,
                        y="MSRP",
                        title=f"MSRP Distribution by {selected_feature}",
                        template="plotly_dark",
                        hover_data=["Car_Name"]
                    )
                    fig_box.update_layout(xaxis_title=selected_feature, yaxis_title="MSRP", height=500)
                    st.plotly_chart(fig_box, use_container_width=True)
       
    # -------------------------
    # Page 3: Find My Dream Car
    # -------------------------
    def page_find_dream_car():
        st.markdown("<div class='card'><h2>Find Your Dream Car 🚀</h2><p class='caption'>Enter your ideal car specifications below, and our model will find the best matches for you.</p></div>", unsafe_allow_html=True)
        if df.empty: return
        
  

        st.markdown("---")
        
        st.subheader("Define Your Ideal Car")
        col1, col2 = st.columns(2)
        with col1:
            price_range = st.slider("Ideal Price Range ($)", min_value=0, max_value=int(df['MSRP'].max()), value=(50000, 150000))
            hp_val = st.slider("Engine Horsepower (HP)", min_value=0, max_value=int(df['Engine HP'].max()), value=250)
            cyl_val = st.slider("Engine Cylinders", min_value=0, max_value=int(df['Engine Cylinders'].max()), value=6)
        with col2:
            year_val = st.slider("Model Year", min_value=int(df['Year'].min()), max_value=int(df['Year'].max()), value=2015)
            trans_type = st.multiselect("Transmission Type", options=df['Transmission Type'].unique(), default=['AUTOMATED_MANUAL', 'AUTOMATIC'])
            doors_val = st.slider("Number of Doors", min_value=int(df['Number of Doors'].min()), max_value=int(df['Number of Doors'].max()), value=4)

        if st.button("Find My Dream Car", use_container_width=True):
            with st.spinner("Searching for the perfect match..."):
                
                # Prepare data for Nearest Neighbors
                features = df[['MSRP', 'Engine HP', 'Engine Cylinders', 'Year', 'Number of Doors']]
                scaler = StandardScaler()
                features_scaled = scaler.fit_transform(features)

                # User's ideal car vector
                ideal_car_vector = [[(price_range[0]+price_range[1])/2, hp_val, cyl_val, year_val, doors_val]]
                ideal_car_scaled = scaler.transform(ideal_car_vector)

                # Find nearest neighbors
                nn = NearestNeighbors(n_neighbors=min(5, len(features_scaled)))
                nn.fit(features_scaled)
                distances, indices = nn.kneighbors(ideal_car_scaled)

                st.success("Found your dream cars! Here are the top matches:")
                
                # Display results with images and details
                for i, idx in enumerate(indices[0]):
                    car_data = df.iloc[idx]
                    col_img, col_info = st.columns([1, 2])
                    with col_img:
                        # Using local image path
                        img_path = CAR_IMAGE_PATHS.get(car_data['Car_Name'], CAR_IMAGE_PATHS.get(car_data['Make'], CAR_IMAGE_PATHS['Unknown']))
                        if not os.path.exists(img_path):
                            img_path = CAR_IMAGE_PATHS['Unknown']
                        st.image(img_path, use_container_width=True)
                    with col_info:
                        st.markdown(f"**Match #{i+1}: {car_data['Car_Name']} ({int(car_data['Year'])})**")
                        st.write(f"**Price:** ${int(car_data['MSRP']):,}")
                        st.write(f"**HP:** {int(car_data['Engine HP'])} | **Cylinders:** {int(car_data['Engine Cylinders'])}")
                        st.write(f"**Transmission:** {car_data['Transmission Type']} | **Doors:** {int(car_data['Number of Doors'])}")
                    st.markdown("---")
            
        

    # -------------------------
    # Page 4: Search Brands
    # -------------------------
    def page_search_brands():
        st.markdown("<div class='card'><h2>Search Brands by Popularity</h2><p class='caption'>Explore car models from each brand and see their price vs. horsepower.</p></div>", unsafe_allow_html=True)
        if df.empty: return
        
        # New: Add a small viz here
        st.markdown("---")
        st.subheader("Quick Insight: Brands with Most Models")
        most_models = df.groupby('Make')['Model'].nunique().sort_values(ascending=False).head(10).reset_index()
        fig_most_models = px.bar(
            most_models.sort_values('Model', ascending=True),
            x='Model',
            y='Make',
            orientation='h',
            title='Top 10 Brands by Number of Unique Models',
            template='plotly_dark',
            height=300
        )
        st.plotly_chart(fig_most_models, use_container_width=True)
        st.markdown("---")

        make_popularity = df.groupby('Make')['Popularity'].mean().sort_values(ascending=False).index.tolist()
        
        selected_make = st.selectbox("Select a Car Brand (Sorted by Popularity)", make_popularity)

        if selected_make:
            brand_df = df[df['Make'] == selected_make]
            
            # NEW: Add the brand's image
            st.markdown("---")
            img_path = CAR_IMAGE_PATHS.get(selected_make, CAR_IMAGE_PATHS['Unknown'])
            if os.path.exists(img_path):
                st.image(img_path, width=250)
            st.markdown("---")

            st.subheader(f"Models for {selected_make}")
            
            # Scatter plot for models of the selected brand
            fig = px.scatter(brand_df, x="Engine HP", y="MSRP", size="Popularity", color="Model",
                            hover_name="Car_Name", template="plotly_dark",
                            title=f"Models from {selected_make}: MSRP vs. Engine HP")
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            # Show detailed table for models
            st.markdown("### Model Details")
            st.dataframe(brand_df[['Model', 'Year', 'MSRP', 'Engine HP', 'Engine Cylinders', 'Popularity']].reset_index(drop=True), use_container_width=True)
    # -------------------------
    # Page 5: Data & About
    # -------------------------
    def page_data_about():
        st.markdown("<div class='card'><h2>About This Project</h2><p class='caption'>A demonstration of advanced data analysis and visualization with Streamlit.</p></div>", unsafe_allow_html=True)
        st.write("---")
        
        st.markdown("---")
        
        st.subheader("Data Overview")
        if df.empty:
            st.warning("No data loaded.")
            return
            
        st.markdown(f"**Total records:** {len(df):,}")
        st.markdown(f"**Unique brands:** {df['Make'].nunique()}")
        
        # إضافة نطاق قيم Horsepower و Cylinders
        st.markdown(f"**Horsepower Range:** {df['Engine HP'].min():,} - {df['Engine HP'].max():,}")
        st.markdown(f"**Cylinders Range:** {df['Engine Cylinders'].min():,} - {df['Engine Cylinders'].max():,}")

        st.markdown("### Raw Data Preview")
        st.dataframe(df.head(10), use_container_width=True)

        # هنا يتم إضافة الصورة
        # تذكر استبدال هذا المسار بالمسار الفعلي لصورتك
        st.image("images/cars.png", caption="Transformation Type Analysis")
        
        st.markdown("---")
        st.subheader("Project Features")
        st.markdown("""
            - **Interactive Visualizations:** More than 20 charts to explore different aspects of the data.
            - **Smart Car Finder:** A machine learning model that finds the best car for you based on your preferences.
            - **Dynamic Search Page:** Search and analyze car models by brand popularity.
            - **Clean & Professional UI:** Custom dark theme and responsive design using CSS.
        """)
        st.write("---")
    # -------------------------
    # Page selection logic
    # -------------------------
    if page == "Home":
        page_home()
    elif page == "Visualizations":
        page_visualizations()
    elif page == "Find My Dream Car":
        page_find_dream_car()
    elif page == "Search Brands":
        page_search_brands()
    elif page == "Data & About":
        page_data_about()