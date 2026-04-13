import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

from db import (
    insert_manual,
    insert_upload,
    get_manual_predictions,
    get_upload_predictions
)

from utils.extraction import process_uploaded_report
from utils.parsing import extract_glucose, extract_bp, extract_bmi


# -------------------------------
# 🔹 CONFIG
# -------------------------------
st.set_page_config(page_title="InsurEase", layout="wide")

# -------------------------------
# 🔹 SIDEBAR
# -------------------------------
st.sidebar.title("🩺 InsurEase")

mode = st.sidebar.radio(
    "Choose Input Method",
    ["Manual Entry", "Upload Lab Report"]
)

st.sidebar.markdown("---")
st.sidebar.info("Predict insurance costs using health data.")


# -------------------------------
# 🔹 LOAD MODELS
# -------------------------------
try:
    gender_enc = joblib.load("label_encoder_gender.pkl")
    smoker_enc = joblib.load("label_encoder_smoker.pkl")
    diabetic_enc = joblib.load("label_encoder_diabetic.pkl")
    scaler = joblib.load("scaler.pkl")
    model = joblib.load("best_model.pkl")
except FileNotFoundError as e:
    st.error(f"Missing file: {e.filename}")
    st.stop()


# -------------------------------
# 🔹 SESSION STATE
# -------------------------------
defaults = {
    "bmi": 25.0,
    "bloodpressure": 120,
    "age": 30,
    "diabetic": "no",
    "data_loaded": False
}

for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val


# -------------------------------
# 🔹 TABS
# -------------------------------
tab1, tab2, tab3 = st.tabs([
    "📄 Input",
    "📊 Prediction",
    "📈 History"
])


# =========================================================
# 🧩 TAB 1 — INPUT
# =========================================================
with tab1:

    st.header("📄 Enter / Upload Data")

    # 🔹 FILE UPLOAD
    if mode == "Upload Lab Report":
        uploaded_file = st.file_uploader(
            "Upload Lab Report",
            type=["pdf", "jpg", "png"]
        )

        if uploaded_file and not st.session_state["data_loaded"]:
            with st.spinner("Extracting data..."):
                raw_text = process_uploaded_report(uploaded_file)

                glucose = extract_glucose(raw_text)
                bp_sys, bp_dia = extract_bp(raw_text)
                bmi_val = extract_bmi(raw_text)

                if glucose:
                    st.session_state["diabetic"] = "yes" if glucose > 126 else "no"

                if bmi_val:
                    st.session_state["bmi"] = bmi_val

                if bp_sys:
                    st.session_state["bloodpressure"] = bp_sys

                st.session_state["data_loaded"] = True

            st.success("✅ Data extracted successfully!")

        if st.button("Reset Upload"):
            st.session_state["data_loaded"] = False


    # 🔹 FORM
    with st.form("input_form"):

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age", 0, 100, key="age")
            bmi = st.number_input("BMI", 0.0, 80.0, key="bmi")
            bp = st.number_input("Blood Pressure", 50, 200, key="bloodpressure")

        with col2:
            children = st.number_input("Children", 0, 10)
            gender = st.selectbox("Gender", ["male", "female"])
            diabetic = st.selectbox(
                "Diabetic",
                ["yes", "no"],
                index=0 if st.session_state["diabetic"] == "yes" else 1
            )
            smoker = st.selectbox("Smoker", ["yes", "no"])

        submitted = st.form_submit_button("🚀 Predict")

        if submitted:
            st.session_state["predict"] = {
                "age": age,
                "bmi": bmi,
                "bp": bp,
                "children": children,
                "gender": gender,
                "diabetic": diabetic,
                "smoker": smoker
            }

            st.success("Data ready! Go to Prediction tab 👉")


# =========================================================
# 🧩 TAB 2 — PREDICTION
# =========================================================
with tab2:

    st.header("📊 Prediction Results")

    if "predict" not in st.session_state:
        st.warning("⚠️ Enter data first in Input tab")
    else:
        data = st.session_state["predict"]

        input_df = pd.DataFrame({
            "age": [data["age"]],
            "bmi": [data["bmi"]],
            "bloodpressure": [data["bp"]],
            "children": [data["children"]],
            "gender": [data["gender"]],
            "smoker": [data["smoker"]],
            "diabetic": [data["diabetic"]]
        })

        # Encoding
        input_df["gender"] = gender_enc.transform(input_df["gender"])
        input_df["smoker"] = smoker_enc.transform(input_df["smoker"])
        input_df["diabetic"] = diabetic_enc.transform(input_df["diabetic"])

        # Scaling
        num_cols = ['age', 'bmi', 'bloodpressure', 'children']
        input_df[num_cols] = scaler.transform(input_df[num_cols])

        prediction = model.predict(input_df)[0]

        st.success(f"💰 Estimated Cost: ${prediction:,.2f}")

        # 🔹 Save to DB
        if mode == "Manual Entry":
            insert_manual(**data, predicted_cost=float(prediction))
        else:
            insert_upload(**data, predicted_cost=float(prediction))


# =========================================================
# 🧩 TAB 3 — HISTORY
# =========================================================
with tab3:

    st.header("📈 Prediction History")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Manual History"):
            df = pd.DataFrame(get_manual_predictions(), columns=[
                "ID", "Age", "BMI", "BP", "Children",
                "Gender", "Smoker", "Diabetic",
                "Cost", "Time"
            ])

            st.dataframe(df)

            fig = px.scatter(df, x="Age", y="Cost", color="Smoker")
            st.plotly_chart(fig)

    with col2:
        if st.button("Upload History"):
            df = pd.DataFrame(get_upload_predictions(), columns=[
                "ID", "Age", "BMI", "BP", "Glucose", "Children",
                "Gender", "Smoker", "Diabetic",
                "Cost", "Time"
            ])

            st.dataframe(df)

            fig = px.scatter(df, x="BMI", y="Cost", color="Diabetic")
            st.plotly_chart(fig)