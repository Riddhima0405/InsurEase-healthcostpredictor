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
from utils.parsing import extract_glucose, extract_bp, extract_bmi, clean_text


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
# 🔹 SESSION STATE DEFAULTS
# -------------------------------
defaults = {
    "bmi": 25.0,
    "bloodpressure": 120,
    "age": 30,
    "diabetic": "no",
    "data_loaded": False,
    "glucose": None   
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
            type=["pdf", "jpg", "jpeg", "png"],
            key="lab_uploader"
        )

        if uploaded_file and not st.session_state["data_loaded"]:
            with st.spinner("Extracting data..."):

                raw_text = process_uploaded_report(uploaded_file)
                cleaned = clean_text(raw_text)

                glucose = extract_glucose(cleaned)
                if glucose is not None:
                    st.session_state["glucose"] = float(glucose)
                else:
                    st.session_state["glucose"] = None
                bp_sys, bp_dia = extract_bp(cleaned)
                bmi_val = extract_bmi(cleaned)

                # 🔹 DIABETES LOGIC
                if glucose is not None:
                    st.session_state["diabetic"] = "yes" if float(glucose) >= 126 else "no"

                # 🔹 SAVE VALUES
                if bmi_val:
                    st.session_state["bmi"] = float(bmi_val)

                if bp_sys:
                    st.session_state["bloodpressure"] = int(bp_sys)

                st.session_state["data_loaded"] = True

            st.success("✅ Data extracted successfully!")
            # 🔽 SHOW EXTRACTED INSIGHTS (ADD THIS)

        st.markdown("### 🧠 Extracted Health Insights")

        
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
            st.session_state["saved"] = False  # allow exactly one DB save per Predict click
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

        # 🔥 FIX: SAFE ENCODING
        gender_map = {v.lower(): v for v in gender_enc.classes_}
        smoker_map = {v.lower(): v for v in smoker_enc.classes_}
        diabetic_map = {v.lower(): v for v in diabetic_enc.classes_}

        input_df["gender"] = input_df["gender"].str.strip().str.lower().map(gender_map)
        input_df["smoker"] = input_df["smoker"].str.strip().str.lower().map(smoker_map)
        input_df["diabetic"] = input_df["diabetic"].str.strip().str.lower().map(diabetic_map)

        # Encode
        input_df["gender"] = gender_enc.transform(input_df["gender"])
        input_df["smoker"] = smoker_enc.transform(input_df["smoker"])
        input_df["diabetic"] = diabetic_enc.transform(input_df["diabetic"])

        # Scale
        num_cols = ['age', 'bmi', 'bloodpressure', 'children']
        input_df[num_cols] = scaler.transform(input_df[num_cols])

        # Column order MUST match the order used when the model was trained
        # (see X = df[[...]] in Health_Cost_Prediction.ipynb)
        feature_order = ['age', 'gender', 'bmi', 'bloodpressure', 'diabetic', 'children', 'smoker']

        # Pass a DataFrame (not .values) so XGBoost checks the column names
        # and raises an error on a mismatch instead of silently mixing features up.
        X_final = input_df[feature_order]

        prediction = model.predict(X_final)[0]

        st.success(f"💰 Estimated Cost: ${prediction:,.2f}")
        # -------------------------------
        # 🔹 HEALTH INSIGHTS (ADD HERE)
        # -------------------------------
        st.divider()
        st.markdown("### 🧠 Health Insights")

        # BMI Category
        def get_bmi_category(bmi):
            if bmi is None:
                return "Unknown"
            if bmi < 18.5:
                return "Underweight"
            elif bmi < 25:
                return "Normal"
            elif bmi < 30:
                return "Overweight"
            else:
                return "Obese"

        bmi_val = data["bmi"]
        bmi_category = get_bmi_category(bmi_val)

        # Hypertension
        bp_val = data["bp"]
        hypertension = "yes" if bp_val > 140 else "no"

        # Diabetes (from OCR/session)
        glucose_val = st.session_state.get("glucose")
        diabetes_status = "yes" if glucose_val and glucose_val > 126 else "no"

        # DISPLAY (COLORED METRICS)
        col1, col2, col3 = st.columns(3)

        # BMI
        bmi_risk = bmi_category in ["Overweight", "Obese"]
        col1.metric(
            "BMI Category",
            bmi_category,
            delta="Risk" if bmi_risk else "Healthy",
            delta_color="inverse" if bmi_risk else "normal"
        )

        # Hypertension
        bp_risk = hypertension == "yes"
        col2.metric(
            "Hypertension",
            hypertension,
            delta="High" if bp_risk else "Normal",
            delta_color="inverse" if bp_risk else "normal"
        )

        # Diabetes
        diabetes_risk = diabetes_status == "yes"
        col3.metric(
            "Diabetes",
            diabetes_status,
            delta="High" if diabetes_risk else "Normal",
            delta_color="inverse" if diabetes_risk else "normal"
        )
        # 🔹 Save to DB (once per Predict click; Streamlit reruns this block on every interaction)
        if not st.session_state.get("saved", False):
            if mode == "Manual Entry":
                insert_manual(**data, cost=float(prediction))
            else:
                insert_upload(
                    age=data["age"],
                    bmi=data["bmi"],
                    bp=data["bp"],
                    glucose=st.session_state.get("glucose", None),
                    children=data["children"],
                    gender=data["gender"],
                    smoker=data["smoker"],
                    diabetic=data["diabetic"],
                    cost=float(prediction)
                )
            st.session_state["saved"] = True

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
            csv = df.to_csv(index=False).encode('utf-8')

            st.download_button(
            label="Download Manual Data as CSV",
            data=csv,
            file_name="manual_predictions.csv",
            mime="text/csv"
            )  

            if not df.empty:
                st.subheader("Cost vs Age (Interactive)")

                fig = px.scatter(
                df,
                x="Age",
                y="Cost",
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
                y="Cost",
                color="Diabetic",
                size="Age",
                title="BMI vs Insurance Cost"
                )

                st.plotly_chart(fig)

                st.subheader("Average Cost by Smoker")

                smoker_group = df.groupby("Smoker", as_index=False)["Cost"].mean()

                fig = px.bar(
                smoker_group,
                x="Smoker",
                y="Cost",
                color="Smoker",
                title="Smoker vs Insurance Cost"
                )

                st.plotly_chart(fig)

                st.subheader("Average Cost by Gender")

                gender_group = df.groupby("Gender", as_index=False)["Cost"].mean()

                fig = px.bar(
                gender_group,
                x="Gender",
                y="Cost",
                color="Gender",
                title="Gender vs Insurance Cost"
                )

                st.plotly_chart(fig)


    with col2:
        if st.button("Upload History"):
            df = pd.DataFrame(get_upload_predictions(), columns=[
                "ID", "Age", "BMI", "BP", "Glucose", "Children",
                "Gender", "Smoker", "Diabetic",
                "Cost", "Time"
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
            y="Cost",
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
            y="Cost",
            color="Diabetic",
            size="Age",
            title="BMI vs Insurance Cost"
            )

            st.plotly_chart(fig)

            st.subheader("Average Cost by Smoker")

            smoker_group = df.groupby("Smoker", as_index=False)["Cost"].mean()

            fig = px.bar(
            smoker_group,
            x="Smoker",
            y="Cost",
            color="Smoker",
            title="Smoker vs Insurance Cost"
            )

            st.plotly_chart(fig)

            st.subheader("Average Cost by Gender")

            gender_group = df.groupby("Gender", as_index=False)["Cost"].mean()

            fig = px.bar(
            gender_group,
            x="Gender",
            y="Cost",
            color="Gender",
            title="Gender vs Insurance Cost"
            )

            st.plotly_chart(fig)
            