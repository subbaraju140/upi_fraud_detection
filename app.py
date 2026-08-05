import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

MODEL_PATH = Path("models/model.pkl")

st.set_page_config(page_title="UPI Fraud Detection", page_icon="💳", layout="centered")
st.title("UPI Fraud Detection")
st.write("Enter transaction details to check whether the transaction looks suspicious.")

if not MODEL_PATH.exists():
    st.error("Model file not found. Please run train.py first.")
    st.stop()

model = joblib.load(MODEL_PATH)

amount = st.number_input("Transaction Amount", min_value=0.0, step=1.0, value=100.0)
merchant = st.selectbox("Merchant", [0, 1, 2])
device = st.selectbox("Device", [0, 1])
location = st.selectbox("Location", [0, 1, 2])
time = st.slider("Transaction Time", 0, 23, 12)

if st.button("Predict"):
    input_df = pd.DataFrame(
        [[amount, merchant, device, location, time]],
        columns=["amount", "merchant", "device", "location", "time"],
    )
    prediction = model.predict(input_df)[0]
    if prediction == 1:
        st.error("Fraud Transaction Detected")
    else:
        st.success("Safe Transaction")
