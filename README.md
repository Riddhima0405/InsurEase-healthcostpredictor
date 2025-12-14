# InsurEase – Health Insurance Cost Predictor

InsurEase is a machine learning based web application that predicts health insurance costs based on personal and health-related factors.

## Problem Statement
Health insurance premiums vary based on multiple factors and are often difficult to estimate. This project helps users get an approximate insurance cost using ML.

## Features
- Predict insurance cost using trained ML model
- Streamlit-based user interface
- Data preprocessing and feature encoding
- Model evaluation using RMSE and R²

## Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- Streamlit

## Project Structure
- `app/` – Streamlit app
- `best_model.pkl` – Trained ML model
- `scaler.pkl` – Feature scaling
- `label_encoder_*.pkl` – Encoders
- `insurance.xlsx` – Dataset

## How to Run
```bash
pip install -r requirements.txt
streamlit run app.py
