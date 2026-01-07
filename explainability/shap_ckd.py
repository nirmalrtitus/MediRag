import pandas as pd
import shap
import pickle
import os

# ===============================
# PATH SETUP
# ===============================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "ckd_processed.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "ckd_model.pkl")

# ===============================
# LOAD DATA & MODEL
# ===============================
df = pd.read_csv(DATA_PATH)
X = df.drop(columns=['classification'])

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# ===============================
# SHAP EXPLAINER (MODERN API)
# ===============================
explainer = shap.Explainer(model, X)

# Compute SHAP values
shap_values = explainer(X)

# ===============================
# 🔴 IMPORTANT FIX:
# Select POSITIVE CLASS (CKD = class 1)
# ===============================
shap_values_ckd = shap_values[..., 1]

# ===============================
# GLOBAL EXPLANATION
# ===============================
print("📊 Displaying CKD SHAP Summary Plot (Beeswarm)")
shap.plots.beeswarm(shap_values_ckd)

# ===============================
# LOCAL EXPLANATION
# ===============================
patient_index = 0
print(f"🧑 Explaining CKD prediction for patient index {patient_index}")

shap.plots.waterfall(shap_values_ckd[patient_index])
