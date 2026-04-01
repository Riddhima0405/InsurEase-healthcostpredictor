import sqlite3
from datetime import datetime

# Connect to database
conn = sqlite3.connect("insurance.db", check_same_thread=False)
cursor = conn.cursor()

# Create table
cursor.execute("""
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    age INTEGER,
    bmi REAL,
    bloodpressure REAL,
    children INTEGER,
    gender TEXT,
    smoker TEXT,
    diabetic TEXT,
    predicted_cost REAL,
    timestamp TEXT
)
""")

conn.commit()

# Insert function
def insert_prediction(age, bmi, bp, children, gender, smoker, diabetic, cost):
    cursor.execute("""
    INSERT INTO predictions 
    (age, bmi, bloodpressure, children, gender, smoker, diabetic, predicted_cost, timestamp)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (age, bmi, bp, children, gender, smoker, diabetic, cost, datetime.now()))
    
    conn.commit()

# Fetch data
def get_all_predictions():
    cursor.execute("SELECT * FROM predictions")
    return cursor.fetchall()