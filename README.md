# InsurEase – Health Insurance Cost Predictor

**InsurEase** is a machine learning–based web application that predicts health insurance costs based on personal and health-related factors.

---

## Problem Statement
Health insurance premiums vary based on multiple factors and are often difficult to estimate. This project helps users get an approximate insurance cost using ML.

---

## Features
- Predict insurance cost using a trained ML model
- Streamlit-based user interface
- Data preprocessing and feature encoding
- **Lab report upload & OCR extraction** for:
  - Blood glucose → auto-detect diabetic status
  - BMI → auto-calculate BMI category
  - Blood pressure → detect hypertension risk
- Model evaluation using RMSE and R²
- Option to manually input all values if lab report is unavailable

---

## Tech Stack
- **Python**
- **Libraries:** Pandas, NumPy, Scikit-learn, Streamlit
- **Other Tools:** Tesseract OCR (for lab report extraction)

---

## Project Structure
app.py – Main Streamlit app
utils/ – Helper scripts
├─ extraction.py – Lab report text extraction
└─ parsing.py – Feature extraction from raw text
best_model.pkl – Trained ML model
scaler.pkl – Feature scaling object
label_encoder_*.pkl – Encoders for categorical features
insurance.xlsx – Dataset
requirements.txt – Python dependencies

## How to Run
```bash
clone repo:
git clone <YOUR_REPO_URL>
cd InsurEase-healthcostpredictor

Install dependencies:
pip install -r requirements.txt

Install Tesseract OCR (required for lab report extraction)
Download and install: https://github.com/tesseract-ocr/tesseract

Make sure the installation path is correctly set in your code:

import pytesseract
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

run the app:
streamlit run app.py
.
