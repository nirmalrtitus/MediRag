import pandas as pd
import shap
import joblib
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("../data/master_dataset.csv")

# Encode categorical variables
encoder = LabelEncoder()
for col in ["gender", "smoking_status", "physical_activity_level"]:
    if col in df.columns:
        df[col] = encoder.fit_transform(df[col])

# Handle missing values
df.fillna(df.median(numeric_only=True), inplace=True)

# -----------------------------
# Detect label columns
# -----------------------------
possible_labels = [
    "ckd_label",
    "anemia_label",
    "hypertension_label",
    "nafld_label",
    "diabetes",
    "diabetes_label"
]

label_cols = [col for col in possible_labels if col in df.columns]
print("Using label columns:", label_cols)

# Feature matrix
X = df.drop(columns=label_cols)

# Use sample for stability & speed
X_sample = X.sample(n=1000, random_state=42)

# -----------------------------
# SHAP Explainability
# -----------------------------
for label in label_cols:
    disease = label.replace("_label", "").upper()
    print(f"\nGenerating SHAP for {disease}...")

    model_name = label.replace("_label", "")
    model = joblib.load(f"../models/{model_name}_rf_model.pkl")

    # ✅ Use modern unified SHAP API
    explainer = shap.Explainer(model, X_sample)

    shap_values = explainer(
        X_sample,
        check_additivity=False
    )

    # Binary classification → class 1
    shap_values_class1 = shap_values[..., 1]

    plt.figure()
    shap.summary_plot(
        shap_values_class1,
        X_sample,
        show=False
    )
    plt.title(f"{disease} - SHAP Feature Importance")
    plt.savefig(f"{disease}_shap_summary.png", bbox_inches="tight")
    plt.close()

print("\n✅ SHAP graphs generated successfully for all diseases!")
