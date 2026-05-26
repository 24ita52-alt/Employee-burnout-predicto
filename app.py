import streamlit as st
import pandas as pd
import joblib
from PIL import Image
import psycopg2
conn = psycopg2.connect(
    host="localhost",
    database="burnout_db",
    user="postgres",
    password="tharun56"
)

cursor = conn.cursor()
# Load
model = joblib.load("models/burnout_model.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")

st.set_page_config(page_title="Burnout Predictor")

st.title("Employee Burnout Prediction Dashboard")

experience = st.selectbox(
    "Experience Level",
    ["Junior", "Mid", "Senior"]
)

day = st.slider("Day", 1, 365, 100)
ai_usage = st.slider("AI Tool Usage %", 0, 100, 50)
hours = st.slider("Hours Coded", 0, 16, 8)
complexity = st.slider("Code Complexity Score", 1, 10, 5)
bugs = st.slider("Bugs Introduced", 0, 20, 5)
tasks = st.slider("Tasks Completed", 0, 50, 10)
stress = st.slider("Stress Level", 1, 10, 5)

if st.button("Predict Burnout Risk"):
    input_data = pd.DataFrame([{
        "Day": day,
        "Experience_Level": experience,
        "AI_Tool_Usage_%": ai_usage,
        "Hours_Coded": hours,
        "Code_Complexity_Score": complexity,
        "Bugs_Introduced": bugs,
        "Tasks_Completed": tasks,
        "Stress_Level_1_10": stress
    }])

    prediction = model.predict(input_data)
    probabilities = model.predict_proba(input_data)

    result = label_encoder.inverse_transform(prediction)[0]
    confidence = float(max(probabilities[0]) * 100)

    # Save to PostgreSQL
    cursor.execute(
        """
        INSERT INTO predictions (burnout_risk, confidence)
        VALUES (%s, %s)
        """,
        (result, confidence)
    )

    conn.commit()

    st.success(f"Predicted Burnout Risk: {result}")
    st.info(f"Confidence: {confidence:.2f}%")

try:
    image = Image.open("outputs/feature_importance.png")
    st.image(image)
except:
    st.warning("Train the model first to generate feature importance chart.")