import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.write("Current working directory:", os.getcwd())

# 1️⃣ Load saved LabelEncoders, scaler, and model
try:
    gender_enc = joblib.load("label_encoder_gender.pkl")
    smoker_enc = joblib.load("label_encoder_smoker.pkl")
    diabetic_enc = joblib.load("label_encoder_diabetic.pkl")
    scaler = joblib.load("scaler.pkl")
    model = joblib.load("best_model.pkl")
except FileNotFoundError as e:
    st.error(f"Missing file: {e.filename}. Make sure all required files exist!")
    st.stop()

st.title("Health Insurance Payment Predictor")
st.markdown("<h4 style='text-align:center;'>Enter the details below to estimate your insurance payment amount</h4>", 
            unsafe_allow_html=True)

# 2️⃣ Input form
with st.form("input_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age:", min_value=0, max_value=100, value=30)
        bmi = st.number_input("BMI:", min_value=0.0, max_value=80.0, value=25.0)
        bloodpressure = st.number_input("Blood Pressure:", min_value=50, max_value=200, value=120)  # match training

    with col2:
        children = st.number_input("Number of Children:", min_value=0, max_value=10, value=0)
        gender = st.selectbox("Gender:", ["male", "female"])
        diabetic = st.selectbox("Diabetic:", ["yes", "no"])
        smoker = st.selectbox("Smoker:", ["yes", "no"])

    submit = st.form_submit_button("Predict Payment")

# 3️⃣ Process input and predict
if submit:
    # Create DataFrame with exact feature names used in training
    input_data = pd.DataFrame({
        "age": [age],
        "bmi": [bmi],
        "bloodpressure": [bloodpressure],  # match scaler column
        "children": [children],
        "gender": [gender],
        "smoker": [smoker],
        "diabetic": [diabetic]
    })

    # Map input to match LabelEncoder classes
    gender_map = {v.lower(): v for v in gender_enc.classes_}
    smoker_map = {v.lower(): v for v in smoker_enc.classes_}
    diabetic_map = {v.lower(): v for v in diabetic_enc.classes_}

    input_data["gender"] = input_data["gender"].str.lower().map(gender_map)
    input_data["smoker"] = input_data["smoker"].str.lower().map(smoker_map)
    input_data["diabetic"] = input_data["diabetic"].str.lower().map(diabetic_map)

    # Transform categorical features
    input_data["gender"] = gender_enc.transform(input_data["gender"])
    input_data["smoker"] = smoker_enc.transform(input_data["smoker"])
    input_data["diabetic"] = diabetic_enc.transform(input_data["diabetic"])

    # Scale numerical features (column names must match training)
    num_cols = ['age', 'bmi', 'bloodpressure', 'children']
    input_data[num_cols] = scaler.transform(input_data[num_cols])

    # Ensure feature order matches model training
    feature_cols = ['age', 'bmi', 'bloodpressure', 'children', 'gender', 'smoker', 'diabetic']
    X_final = input_data[feature_cols].values

    # Make prediction
    prediction = model.predict(X_final)

    # Display result
    st.subheader("Predicted Insurance Payment")
    st.success(f"**Estimated Insurance Payment Amount:** ${prediction[0]:,.2f}")
