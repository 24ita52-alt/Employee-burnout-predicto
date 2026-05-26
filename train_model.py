import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from xgboost import XGBClassifier

# Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# Load dataset
df = pd.read_csv("dataset/ai_workplace_productivity_burnout.csv")

print("Dataset Shape:", df.shape)

# Drop leakage + irrelevant columns
df = df.drop(columns=["User_ID", "Current_Burnout_Score"])

# Features / Target
X = df.drop("Burnout_Risk", axis=1)
y = df["Burnout_Risk"]

# Encode target
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Feature types
categorical_features = ["Experience_Leve"
"l"]

numerical_features = [
    "Day",
    "AI_Tool_Usage_%",
    "Hours_Coded",
    "Code_Complexity_Score",
    "Bugs_Introduced",
    "Tasks_Completed",
    "Stress_Level_1_10"
]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numerical_features)
    ]
)

# Model
model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    objective="multi:softprob",
    eval_metric="mlogloss",
    random_state=42
)

# Pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", model)
])

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

print("Training started...")

# Train
pipeline.fit(X_train, y_train)

print("Training completed.")

# Predict
y_pred = pipeline.predict(X_test)

# Metrics
accuracy = accuracy_score(y_test, y_pred)

print(f"\nAccuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=label_encoder.classes_
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model
joblib.dump(pipeline, "models/burnout_model.pkl")
joblib.dump(label_encoder, "models/label_encoder.pkl")

print("\nModel saved successfully.")

# Feature Importance
classifier = pipeline.named_steps["classifier"]
importances = classifier.feature_importances_

feature_names = (
    pipeline.named_steps["preprocessor"]
    .get_feature_names_out()
)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

plt.figure(figsize=(10, 6))
plt.barh(
    importance_df["Feature"][:10],
    importance_df["Importance"][:10]
)
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Top 10 Important Features")
plt.tight_layout()
plt.savefig("outputs/feature_importance.png")

print("Feature importance chart saved.")