import os
import streamlit as st
import numpy as np
import pandas as pd
import pickle

# load pipeline
model_path = os.path.join(os.path.dirname(__file__), "..", "models", "churn_model_pipeline.pkl")

with open(model_path, "rb") as f:
    model = pickle.load(f)

st.title("Telecom Churn Predictor")

st.write("Fill in customer details and get a churn prediction.")
import streamlit as st

st.title("Telecom Customer Churn Predictor")

gender = st.selectbox("Gender", ["Male", "Female"])
age = st.number_input("Age", 18, 100, 30)
married = st.selectbox("Married", ["Yes", "No"])
num_dependents = st.number_input("Number of Dependents", 0, 10, 0)
city = st.text_input("City", "Los Angeles")
zip_code = st.text_input("Zip Code", "90001")
latitude = st.number_input("Latitude", -90.0, 90.0, 34.05)
longitude = st.number_input("Longitude", -180.0, 180.0, -118.24)
num_referrals = st.number_input("Number of Referrals", 0, 20, 0)
tenure = st.number_input("Tenure in Months", 0, 72, 12)
offer = st.selectbox("Offer", ["None", "Offer A", "Offer B", "Offer C"])
phone_service = st.selectbox("Phone Service", ["Yes", "No"])
avg_long_distance = st.number_input("Avg Monthly Long Distance Charges", 0.0, 500.0, 20.0)
multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No"])
internet_service = st.selectbox("Internet Service", ["Yes", "No"])
internet_type = st.selectbox("Internet Type", ["Fiber Optic", "DSL", "Cable", "None"])
avg_gb = st.number_input("Avg Monthly GB Download", 0.0, 1000.0, 50.0)
online_security = st.selectbox("Online Security", ["Yes", "No"])
online_backup = st.selectbox("Online Backup", ["Yes", "No"])
device_protection = st.selectbox("Device Protection Plan", ["Yes", "No"])
premium_support = st.selectbox("Premium Tech Support", ["Yes", "No"])
streaming_tv = st.selectbox("Streaming TV", ["Yes", "No"])
streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No"])
streaming_music = st.selectbox("Streaming Music", ["Yes", "No"])
unlimited_data = st.selectbox("Unlimited Data", ["Yes", "No"])
contract = st.selectbox("Contract", ["Month-to-Month", "One Year", "Two Year"])
paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
payment_method = st.selectbox("Payment Method", ["Credit Card", "Bank Transfer", "Electronic Check", "Mailed Check"])
monthly_charge = st.number_input("Monthly Charge", 0.0, 500.0, 70.0)
total_charges = st.number_input("Total Charges", 0.0, 20000.0, 2000.0)
total_refunds = st.number_input("Total Refunds", 0.0, 20000.0, 0.0)
extra_data_charges = st.number_input("Total Extra Data Charges", 0.0, 20000.0, 0.0)
total_long_distance_charges = st.number_input("Total Long Distance Charges", 0.0, 20000.0, 0.0)
total_revenue = st.number_input("Total Revenue", 0.0, 50000.0, 2000.0)

# build a single-row DataFrame with SAME column names your model expects
input_dict = {
    "Gender": gender,
    "Age": age,
    "Married": married,
    "Number of Dependents": num_dependents,
    "City": city,
    "Zip Code": zip_code,
    "Latitude": latitude,
    "Longitude": longitude,
    "Number of Referrals": num_referrals,
    "Tenure in Months": tenure,
    "Offer": offer,
    "Phone Service": phone_service,
    "Avg Monthly Long Distance Charges": avg_long_distance,
    "Multiple Lines": multiple_lines,
    "Internet Service": internet_service,
    "Internet Type": internet_type,
    "Avg Monthly GB Download": avg_gb,
    "Online Security": online_security,
    "Online Backup": online_backup,
    "Device Protection Plan": device_protection,
    "Premium Tech Support": premium_support,
    "Streaming TV": streaming_tv,
    "Streaming Movies": streaming_movies,
    "Streaming Music": streaming_music,
    "Unlimited Data": unlimited_data,
    "Contract": contract,
    "Paperless Billing": paperless_billing,
    "Payment Method": payment_method,
    "Monthly Charge": monthly_charge,
    "Total Charges": total_charges,
    "Total Refunds": total_refunds,
    "Total Extra Data Charges": extra_data_charges,
    "Total Long Distance Charges": total_long_distance_charges,
    "Total Revenue": total_revenue,
}
input_df = pd.DataFrame([input_dict])

if st.button("Predict churn"):
    prob = model.predict_proba(input_df)[0, 1]
    pred = model.predict(input_df)[0]
    st.write(f"Churn probability: **{prob:.2%}**")
    st.write("Prediction: **Churned**" if pred == 1 else "Prediction: **Not churned**")
