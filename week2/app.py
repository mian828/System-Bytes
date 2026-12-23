"""Streamlit prediction interface (bonus).  Run:  streamlit run app.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import pandas as pd
import streamlit as st
from config import VALID_RANGES, VALID_CHOICES
from predict import load_model, predict_price

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")
st.title("🏠 House Price Predictor")
art = load_model()
st.caption(f"Model: {art['model_name']} - estimates only, not guaranteed market prices.")

c1, c2 = st.columns(2)
with c1:
    area = st.number_input("Area (sq ft)", *VALID_RANGES["area"], 5000)
    bedrooms = st.number_input("Bedrooms", *VALID_RANGES["bedrooms"], 3)
    bathrooms = st.number_input("Bathrooms", *VALID_RANGES["bathrooms"], 2)
    stories = st.number_input("Floors", *VALID_RANGES["stories"], 2)
    parking = st.number_input("Parking spaces", *VALID_RANGES["parking"], 1)
with c2:
    yn = {k: st.selectbox(k.capitalize(), ["no", "yes"]) for k in
          ["mainroad", "guestroom", "basement", "hotwaterheating", "airconditioning", "prefarea"]}
    furn = st.selectbox("Furnishing", VALID_CHOICES["furnishingstatus"], index=1)

if st.button("Predict price", type="primary"):
    try:
        price = predict_price(dict(area=area, bedrooms=bedrooms, bathrooms=bathrooms,
                                   stories=stories, parking=parking, furnishingstatus=furn, **yn))
        st.success(f"Estimated price: {price:,.0f}")
    except ValueError as e:
        st.error(str(e))

st.subheader("Effect of area on predicted price")
base = dict(bedrooms=bedrooms, bathrooms=bathrooms, stories=stories, parking=parking,
            furnishingstatus=furn, **yn)
areas = list(range(1500, 12001, 500))
st.line_chart(pd.DataFrame({"Predicted price": [predict_price({**base, "area": a}) for a in areas]},
                           index=areas))
