import joblib
import pandas as pd

# Load model
model = joblib.load("models/burnout_model.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")

print("=== Employee Burnout Prediction ===\n")

day = int(input("Day: "))
experience = input("Experience Level (Junior/Mid/Senior): ")
ai_usage = float(input("AI Tool Usage %: "))
hours = float(input("Hours Coded: "))
complexity = int(input("Code Complexity Score (1-10): "))
bugs = int(input("Bugs Introduced: "))
tasks = float(input("Tasks Completed: "))
stress = int(input("Stress Level (1-10): "))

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

predicted_label = label_encoder.inverse_transform(prediction)[0]
confidence = max(probabilities[0]) * 100

print(f"\nPredicted Burnout Risk: {predicted_label}")
print(f"Confidence: {confidence:.2f}%")