import os
import pickle
import pandas as pd
import shap

from rag.retriever import retrieve_context

# ===============================
# PATH SETUP
# ===============================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------- CKD ----------
CKD_MODEL_PATH = os.path.join(BASE_DIR, "models", "ckd_model.pkl")
CKD_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "ckd_processed.csv")

with open(CKD_MODEL_PATH, "rb") as f:
    ckd_model = pickle.load(f)

ckd_df = pd.read_csv(CKD_DATA_PATH)
X_ckd = ckd_df.drop(columns=["classification"])
ckd_explainer = shap.Explainer(ckd_model, X_ckd)

# ---------- ANEMIA ----------
ANEMIA_MODEL_PATH = os.path.join(BASE_DIR, "models", "anemia_model.pkl")
ANEMIA_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "anemia_processed.csv")

with open(ANEMIA_MODEL_PATH, "rb") as f:
    anemia_model = pickle.load(f)

anemia_df = pd.read_csv(ANEMIA_DATA_PATH)
X_anemia = anemia_df.drop(columns=["Result"])
anemia_explainer = shap.Explainer(anemia_model, X_anemia)

# ===============================
# CKD PREDICTION PIPELINE
# ===============================
def meditrag_predict_ckd(patient_input: dict):
    patient_df = pd.DataFrame([patient_input])

    prediction = ckd_model.predict(patient_df)[0]
    label = "CKD" if prediction == 1 else "Not CKD"

    shap_values = ckd_explainer(patient_df)[..., 1]

    shap_df = pd.DataFrame({
        "feature": patient_df.columns,
        "contribution": shap_values.values[0]
    }).sort_values(by="contribution", key=abs, ascending=False)

    context = retrieve_context("chronic kidney disease risk factors")

    return {
        "prediction": label,
        "top_contributing_features": shap_df.head(5).to_dict(orient="records"),
        "patient_context": context
    }

# ===============================
# ANEMIA PREDICTION PIPELINE
# ===============================
def meditrag_predict_anemia(patient_input: dict):
    patient_df = pd.DataFrame([patient_input])

    prediction = anemia_model.predict(patient_df)[0]
    label = "Anemic" if prediction == 1 else "Normal"

    shap_values = anemia_explainer(patient_df)

    shap_df = pd.DataFrame({
        "feature": patient_df.columns,
        "contribution": shap_values.values[0]
    }).sort_values(by="contribution", key=abs, ascending=False)

    return {
        "prediction": label,
        "top_contributing_features": shap_df.head(5).to_dict(orient="records"),
        "patient_context": "Anemia prediction does not require historical context."
    }
