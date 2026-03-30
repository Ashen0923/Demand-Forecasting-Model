import streamlit as st
import numpy as np
import pandas as pd
import pickle

@st.cache_resource
def load_artifacts():
    with open("label_encoders.pkl", "rb") as f:
        label_encoders = pickle.load(f)
    with open('xgb_model.pkl', 'rb') as f:
        model = pickle.load(f)
    return label_encoders, model

label_encoders, model = load_artifacts()  # ✅ Fixed unpacking order

st.title("Demand Forecasting App")

st.subheader("Input Features")  # ✅ Use subheader for labeled sections
st.divider()                     # ✅ divider() takes no arguments

price = st.number_input("Price", value=0.0, min_value=0.0)
discount = st.number_input("Discount", value=0.0, min_value=0.0)
inventory_level = st.number_input("Inventory Level", value=0.0, min_value=0.0)
promotion = st.selectbox("Promotion", [0, 1])  # ✅ Removed trailing comma
competitor_pricing = st.number_input("Competitor Pricing", value=0.0, min_value=0.0)
category = st.selectbox("Category", label_encoders['Category'].classes_.tolist())

input_data = pd.DataFrame({
    'Price': [price],
    'Discount': [discount],
    'Inventory Level': [inventory_level],
    'Promotion': [promotion],
    'Competitor Pricing': [competitor_pricing],
    'Category': [category]
})

for col, encoder in label_encoders.items():
    if col in input_data.columns:
        input_data[col] = encoder.transform(input_data[col])

st.subheader("Prediction")  # ✅ Same fix here
st.divider()

if st.button("Predict Demand"):
    prediction = model.predict(input_data)
    st.success(f"Predicted Demand: {int(prediction[0])}")  # ✅ Index with [0]