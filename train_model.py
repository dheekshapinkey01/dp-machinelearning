
import pandas as pd
import joblib
import json

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load the dataset
data = pd.read_csv("ml_student_scores_v1.csv")

# 2. Create PASS / FAIL labels
data["result"] = (data["final_score"] > 90).astype(int)

# 3. Select input features
features = [
    "study_hours_per_week",
    "attendance_pct",
    "sleep_hours",
    "practice_tests_taken",
    "previous_score"
]

X = data[features]
y = data["result"]

# 4. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Build the machine learning pipeline
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
])

# 6. Train the model
model.fit(X_train, y_train)

# 7. Evaluate the model
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", round(accuracy, 3))
print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# 8. Save the trained model
joblib.dump(model, "model.joblib")

# 9. Save model information
model_info = {
    "model_name": "Logistic Regression",
    "pass_rule": "Final score above 90",
    "accuracy": round(float(accuracy), 3),
    "features": features,
    "training_records": len(X_train),
    "testing_records": len(X_test)
}

with open("model_info.json", "w") as file:
    json.dump(model_info, file, indent=4)

print("\nModel saved successfully!")

