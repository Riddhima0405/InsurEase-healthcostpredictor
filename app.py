import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px
from db import (
    insert_manual,
    insert_upload,
    get_manual_predictions,
    get_upload_predictions
)

# 🔽 NEW: import extraction logic
from utils.extraction import process_uploaded_report
from utils.parsing import extract_glucose, extract_bp, extract_bmi

st.write("Current working directory:", os.getcwd())

# 🔽 NEW: helper function for BMI category
def get_bmi_category(bmi):
    if bmi is None:
        return None
    if bmi < 18.5:
        return "Underweight"
    elif bmi < 25:
        return "Normal"
    elif bmi < 30:
        return "Overweight"
    else:
        return "Obese"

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

# 🔽 NEW: Choose input mode
mode = st.radio(
    "Choose Input Method:",
    ["Manual Entry", "Upload Lab Report"]
)

# 🔽 Initialize session state defaults
if "bmi" not in st.session_state:
    st.session_state["bmi"] = 25.0
if "bloodpressure" not in st.session_state:
    st.session_state["bloodpressure"] = 120
if "age" not in st.session_state:
    st.session_state["age"] = 30

# 🔽 Upload + Extraction
if mode == "Upload Lab Report":
    uploaded_file = st.file_uploader(
        "Upload Lab Report",
        type=["pdf", "jpg", "jpeg", "png"],
        key="lab_uploader"
    )

    # 🔽 Run extraction only once
    if uploaded_file and not st.session_state.get("data_loaded", False):

        # 🔽 Step 1: Extract raw text
        raw_text = process_uploaded_report(uploaded_file)

        # 🔽 DEBUG: show extracted text
        st.text_area("RAW TEXT DEBUG", raw_text, height=200)

        # 🔽 Step 2: Extract values
        glucose_val = extract_glucose(raw_text)
        bp_sys, bp_dia = extract_bp(raw_text)
        bmi_val = extract_bmi(raw_text)
        st.write("Extracted Glucose:", glucose_val)
        # 🔽 Step 3: Convert glucose → diabetic
        if glucose_val is not None:
            diabetic_val = "yes" if glucose_val > 126 else "no"
            st.session_state["diabetic"] = diabetic_val

        # 🔽 Step 4: Save extracted values into session state
        if bmi_val:
            st.session_state["bmi"] = bmi_val
        if bp_sys:
            st.session_state["bloodpressure"] = bp_sys

        # 🔽 Step 5: Derived insights (NOT model inputs)
        
        # 👉 BMI category
        bmi_category = get_bmi_category(bmi_val)
        if bmi_category:
            st.write("BMI Category:", bmi_category)

        # 👉 Hypertension detection
        if bp_sys is not None and bp_dia is not None:
            hypertension = "yes" if bp_sys >= 140 or bp_dia >= 90 else "no"
            st.write("Hypertension Risk:", hypertension)

        # 🔽 Mark extraction done
        st.session_state["data_loaded"] = True
        if st.button("Reset Upload"):
            st.session_state["data_loaded"] = False
        st.success("Values extracted! You can edit below.")
        st.write("Session Diabetic:", st.session_state.get("diabetic"))
        st.write("DEBUG → Glucose:", glucose_val)
        st.write("DEBUG → Type:", type(glucose_val))
# 2️⃣ Input form
with st.form("input_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Age:",
            min_value=0,
            max_value=100,
            key="age"
        )

        bmi = st.number_input(
            "BMI:",
            min_value=0.0,
            max_value=80.0,
            key="bmi"
        )

        bloodpressure = st.number_input(
            "Blood Pressure:",
            min_value=50,
            max_value=200,
            key="bloodpressure"
        )

    with col2:
        children = st.number_input("Number of Children:", min_value=0, max_value=10, value=0)
        gender = st.selectbox("Gender:", ["male", "female"])

        # 🔽 Auto-filled diabetic value from extraction
        diabetic = st.selectbox(
    "Diabetic:",
    ["yes", "no"],
    index=0 if st.session_state.get("diabetic", "no") == "yes" else 1
)
        smoker = st.selectbox("Smoker:", ["yes", "no"])

    submit = st.form_submit_button("Predict Payment")

# 🔽 DEBUG: final values going into model
st.write("Final BMI Input:", st.session_state.get("bmi"))
st.write("Final BP Input:", st.session_state.get("bloodpressure"))

# 3️⃣ Process input and predict
if submit:
    # Create DataFrame with exact feature names used in training
    input_data = pd.DataFrame({
        "age": [age],
        "bmi": [bmi],
        "bloodpressure": [bloodpressure],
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

    # Scale numerical features
    num_cols = ['age', 'bmi', 'bloodpressure', 'children']
    input_data[num_cols] = scaler.transform(input_data[num_cols])

    # Ensure feature order matches model training
    feature_cols = ['age', 'bmi', 'bloodpressure', 'children', 'gender', 'smoker', 'diabetic']
    X_final = input_data[feature_cols].values

    # Make prediction
    prediction = model.predict(X_final)

    # Display result
    st.subheader("Predicted Insurance Payment")
    st.success(f"Estimated Insurance Payment Amount: ${prediction[0]:,.2f}")

    # 🔽 SAVE TO DATABASE
    # 🔽 SAVE TO DATABASE BASED ON MODE
    if mode == "Manual Entry":
        insert_manual(
            age,
            bmi,
            bloodpressure,
            children,
            gender,
            smoker,
            diabetic,
            float(prediction[0])
        )

    elif mode == "Upload Lab Report":
        insert_upload(
            age,
            bmi,
            bloodpressure,
            glucose_val if 'glucose_val' in locals() else None,
            children,
            gender,
            smoker,
            diabetic,
            float(prediction[0])
        )

# 🔽 SHOW HISTORY
if st.button("Show Manual History"):
    data = get_manual_predictions()

    df = pd.DataFrame(data, columns=[
        "ID", "Age", "BMI", "BP", "Children",
        "Gender", "Smoker", "Diabetic",
        "Predicted Cost", "Timestamp"
    ])

    st.dataframe(df)
    csv = df.to_csv(index=False).encode('utf-8')

    st.download_button(
        label="Download Manual Data as CSV",
        data=csv,
        file_name="manual_predictions.csv",
        mime="text/csv"
    )

    st.subheader("Cost vs Age (Interactive)")

    fig = px.scatter(
        df,
        x="Age",
        y="Predicted Cost",
        color="Smoker",
        size="BMI",
        hover_data=["Gender", "Children"],
        title="Age vs Insurance Cost"
    )

    st.plotly_chart(fig)
    st.subheader("BMI vs Cost")

    fig = px.scatter(
        df,
        x="BMI",
        y="Predicted Cost",
        color="Diabetic",
        size="Age",
        title="BMI vs Insurance Cost"
    )

    st.plotly_chart(fig)

    st.subheader("Average Cost by Smoker")

    smoker_group = df.groupby("Smoker", as_index=False)["Predicted Cost"].mean()

    fig = px.bar(
        smoker_group,
        x="Smoker",
        y="Predicted Cost",
        color="Smoker",
        title="Smoker vs Insurance Cost"
    )

    st.plotly_chart(fig)

    st.subheader("Average Cost by Gender")

    gender_group = df.groupby("Gender", as_index=False)["Predicted Cost"].mean()

    fig = px.bar(
        gender_group,
        x="Gender",
        y="Predicted Cost",
        color="Gender",
        title="Gender vs Insurance Cost"
    )

    st.plotly_chart(fig)

if st.button("Show Upload History"):
    data = get_upload_predictions()

    df = pd.DataFrame(data, columns=[
        "ID", "Age", "BMI", "BP", "Glucose", "Children",
        "Gender", "Smoker", "Diabetic",
        "Predicted Cost", "Timestamp"
    ])

    st.dataframe(df)
    csv = df.to_csv(index=False).encode('utf-8')

    st.download_button(
        label="Download Upload Data as CSV",
        data=csv,
        file_name="upload_predictions.csv",
        mime="text/csv"
    )
    st.subheader("Cost vs Age (Interactive)")

    fig = px.scatter(
        df,
        x="Age",
        y="Predicted Cost",
        color="Smoker",
        size="BMI",
        hover_data=["Gender", "Children"],
        title="Age vs Insurance Cost"
    )

    st.plotly_chart(fig)

    st.subheader("BMI vs Cost")

    fig = px.scatter(
        df,
        x="BMI",
        y="Predicted Cost",
        color="Diabetic",
        size="Age",
        title="BMI vs Insurance Cost"
    )

    st.plotly_chart(fig)

    st.subheader("Average Cost by Smoker")

    smoker_group = df.groupby("Smoker", as_index=False)["Predicted Cost"].mean()

    fig = px.bar(
        smoker_group,
        x="Smoker",
        y="Predicted Cost",
        color="Smoker",
        title="Smoker vs Insurance Cost"
    )

    st.plotly_chart(fig)

    st.subheader("Average Cost by Gender")

    gender_group = df.groupby("Gender", as_index=False)["Predicted Cost"].mean()

    fig = px.bar(
        gender_group,
        x="Gender",
        y="Predicted Cost",
        color="Gender",
        title="Gender vs Insurance Cost"
    )

    st.plotly_chart(fig)