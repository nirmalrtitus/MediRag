import pandas as pd
import shap
import pickle
import os
import matplotlib.pyplot as plt

# ===============================
# PATH SETUP
# ===============================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "anemia_processed.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "anemia_model.pkl")

# ===============================
# LOAD DATA & MODEL
# ===============================
df = pd.read_csv(DATA_PATH)

X = df.drop(columns=['Result'])

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# ===============================
# SHAP EXPLAINER
# ===============================
explainer = shap.Explainer(model, X)
shap_values = explainer(X)

# ===============================
# GLOBAL EXPLANATION
# ===============================
print("📊 Displaying Anemia SHAP Summary Plot")
shap.summary_plot(shap_values, X, show=True)

# ===============================
# LOCAL EXPLANATION
# ===============================
patient_index = 0

print(f"🧑 Explaining prediction for patient index {patient_index}")
shap.plots.waterfall(shap_values[patient_index])
