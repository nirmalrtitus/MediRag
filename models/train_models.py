import os
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# ----------------------------------
# Resolve base directory safely
# ----------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "master_dataset.csv")

# ----------------------------------
# Load dataset
# ----------------------------------
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found at: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)
print("✅ Dataset loaded successfully")

# ----------------------------------
# Encode categorical variables
# ----------------------------------
categorical_cols = ["gender", "smoking_status", "physical_activity_level"]
encoder = LabelEncoder()

for col in categorical_cols:
    if col in df.columns:
        df[col] = encoder.fit_transform(df[col])

# ----------------------------------
# Handle missing values
# ----------------------------------
df.fillna(df.median(numeric_only=True), inplace=True)

# ----------------------------------
# Detect label columns dynamically
# ----------------------------------
possible_labels = [
    "ckd_label",
    "anemia_label",
    "hypertension_label",
    "nafld_label",
    "diabetes",
    "diabetes_label"
]

label_cols = [col for col in possible_labels if col in df.columns]
print("Detected label columns:", label_cols)

# ----------------------------------
# Feature matrix and labels
# ----------------------------------
X = df.drop(columns=label_cols)

# 🔑 SAVE FEATURE NAMES (CRITICAL)
feature_names = X.columns.tolist()
joblib.dump(feature_names, os.path.join(BASE_DIR, "feature_names.pkl"))
print("✅ Feature names saved")

# ----------------------------------
# Train one Random Forest per disease
# ----------------------------------
for label in label_cols:

    disease = label.replace("_label", "")
    print(f"\nTraining Random Forest for {disease.upper()}")

    y = df[label]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    # Evaluation
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"{disease.upper()} Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))

    # Save model
    model_path = os.path.join(BASE_DIR, f"{disease}_rf_model.pkl")
    joblib.dump(model, model_path)

    print(f"✅ Model saved: {model_path}")

print("\n🎉 ALL MODELS TRAINED SUCCESSFULLY")
