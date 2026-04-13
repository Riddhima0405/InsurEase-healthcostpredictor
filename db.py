import os
import sqlite3
from datetime import datetime

# ✅ FIX: Absolute path for DB (VERY IMPORTANT)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
db_path = os.path.join(BASE_DIR, "insurance.db")

conn = sqlite3.connect(db_path, check_same_thread=False)
cursor = conn.cursor()
# Create table
cursor.execute("""
CREATE TABLE IF NOT EXISTS manual_predictions (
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

cursor.execute("""
CREATE TABLE IF NOT EXISTS upload_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    age INTEGER,
    bmi REAL,
    bloodpressure REAL,
    glucose REAL,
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
def insert_manual(age, bmi, bp, children, gender, smoker, diabetic, cost):
    cursor.execute("""
    INSERT INTO manual_predictions 
    (age, bmi, bloodpressure, children, gender, smoker, diabetic, predicted_cost, timestamp)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (age, bmi, bp, children, gender, smoker, diabetic, cost, datetime.now()))
    
    conn.commit()


def insert_upload(age, bmi, bp, glucose, children, gender, smoker, diabetic, cost):
    cursor.execute("""
    INSERT INTO upload_predictions 
    (age, bmi, bloodpressure, glucose, children, gender, smoker, diabetic, predicted_cost, timestamp)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (age, bmi, bp, glucose, children, gender, smoker, diabetic, cost, datetime.now()))
    
    conn.commit()
def get_manual_predictions():
    cursor.execute("SELECT * FROM manual_predictions")
    return cursor.fetchall()

def get_upload_predictions():
    cursor.execute("SELECT * FROM upload_predictions")
    return cursor.fetchall()