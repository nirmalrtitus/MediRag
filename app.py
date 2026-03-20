from flask import Flask, request, jsonify, render_template, send_from_directory
import pandas as pd
import joblib
import shap
import numpy as np
import traceback
import os
from utils.document_parser import parse_txt_report, parse_pdf_report, parse_csv_report

from llm.explanation_generator import generate_final_explanation

app = Flask(__name__)

# =================================================
# LOAD MODELS
# =================================================
models = {
    "ckd": joblib.load("models/ckd_rf_model.pkl"),
    "anemia": joblib.load("models/anemia_rf_model.pkl"),
    "hypertension": joblib.load("models/hypertension_rf_model.pkl"),
    "nafld": joblib.load("models/nafld_rf_model.pkl"),
    "diabetes": joblib.load("models/diabetes_rf_model.pkl")
}

# =================================================
# LOAD FEATURE NAMES
# =================================================
feature_names = joblib.load("models/feature_names.pkl")

# =================================================
# CATEGORICAL MAPPINGS
# =================================================
categorical_mappings = {
    # LabelEncoder sorts alphabetically, so:
    # gender:   Female=0, Male=1
    "gender": {"female": 0, "male": 1, 0: 0, 1: 1},

    # smoking_status: Current=0, Former=1, Never=2
    "smoking_status": {
        "current": 0, "former": 1, "never": 2,
        # numeric pass-through (form sends 0/1/2)
        0: 0, 1: 1, 2: 2
    },

    # physical_activity_level: High=0, Low=1, Moderate=2
    "physical_activity_level": {
        "high": 0, "low": 1, "moderate": 2,
        # numeric pass-through (form sends 0/1/2)
        0: 0, 1: 1, 2: 2
    }
}

# =================================================
# UI ROUTES
# =================================================

@app.route("/")
def home():
    return render_template("home.html")


@app.route("/predict-page")
def predict_page():
    return render_template("predict.html")


@app.route("/result")
def result_page():
    return render_template("result.html")


# =================================================
# SERVE EXPLAINABILITY IMAGES
# =================================================

@app.route("/explainability/<filename>")
def serve_explainability(filename):
    return send_from_directory(os.path.join(os.getcwd(), "explainability"), filename)


# =================================================
# API ROUTE
# =================================================

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json or {}
        clinical_values = data.get("clinical_values", {})
        medical_history = data.get("medical_history", "")

        # -------------------------------------------------
        # BUILD FULL FEATURE VECTOR
        # -------------------------------------------------
        input_data = {feature: 0.0 for feature in feature_names}

        for key, value in clinical_values.items():
            if key in input_data:
                try:
                    input_data[key] = float(value)
                except (TypeError, ValueError):
                    input_data[key] = 0.0

        df = pd.DataFrame([input_data])

        # -------------------------------------------------
        # ENCODE CATEGORICAL FEATURES
        # -------------------------------------------------
        for col, mapping in categorical_mappings.items():
            if col in df.columns:
                raw_val = df.at[0, col]
                # Convert float (e.g. 2.0) → int so dict lookup works reliably
                try:
                    key = int(float(raw_val))
                except (TypeError, ValueError):
                    key = str(raw_val).strip().lower()
                df.at[0, col] = mapping.get(key, 0)

        predictions = {}
        shap_summary_list = []
        shap_features = {}   # per-disease signed SHAP feature importance

        # -------------------------------------------------
        # MODEL PREDICTION + SHAP
        # -------------------------------------------------
        for disease, model in models.items():

            proba = model.predict_proba(df)
            prob = float(proba[0][1]) if proba.shape[1] > 1 else float(proba[0][0])

            # Per-disease thresholds: Hypertension model needs lower threshold due to median sbp=195
            thresholds = {
                "ckd":          0.5,
                "anemia":       0.5,
                "hypertension": 0.25,
                "nafld":        0.5,
                "diabetes":     0.5,
            }

            predictions[disease.upper()] = (
                "High Risk" if prob >= thresholds.get(disease, 0.5) else "Low Risk"
            )

            explainer = shap.TreeExplainer(model)
            shap_values_all = explainer.shap_values(df, check_additivity=False)

            if isinstance(shap_values_all, list):
                shap_vals = shap_values_all[1] if len(shap_values_all) > 1 else shap_values_all[0]
            else:
                shap_vals = shap_values_all

            # ── Guarantee a flat 1-D numpy array (n_features,) ──────────
            # shap_vals may be shape (1, n_features), (n_features,),
            # or even (1, n_features, 2) depending on the SHAP version.
            sv = np.array(shap_vals).flatten()
            # If 3-D (samples × features × classes), take class-1 slice
            raw = np.array(shap_vals)
            if raw.ndim == 3:
                sv = raw[0, :, 1]          # shape → (n_features,)
            elif raw.ndim == 2:
                sv = raw[0]                # shape → (n_features,)
            else:
                sv = raw.flatten()         # already 1-D

            # Confirm length matches feature count
            n_feats = len(df.columns)
            if len(sv) != n_feats:
                # Fallback: use absolute mean across any extra dims
                sv = np.abs(raw).mean(axis=tuple(range(raw.ndim - 1)))

            sv = np.array(sv, dtype=float)   # ensure plain float dtype

            # Top 5 features by absolute SHAP value (descending)
            importance = np.abs(sv)
            top_indices = np.argsort(importance)[-5:][::-1]

            top_features_text = [str(df.columns[i]) for i in top_indices]
            shap_summary_list.append(
                f"{disease.upper()}: {', '.join(top_features_text)}"
            )

            # Build signed feature list for frontend XAI charts
            # Use .item() on numpy scalars to avoid 'cannot convert Series'
            feature_row = df.iloc[0]  # Series indexed by column name
            shap_features[disease.upper()] = [
                {
                    "feature": str(df.columns[i]),
                    "value":      round(float(np.array(feature_row.iloc[i]).flat[0]), 4),
                    "shap_value": round(float(sv[i]), 4)
                }
                for i in top_indices
            ]

        shap_summary = "\n".join(shap_summary_list)

        # -------------------------------------------------
        # LLM EXPLANATION
        # -------------------------------------------------
        explanation = generate_final_explanation(
            predictions=predictions,
            shap_features=shap_features,
            medical_history=medical_history
        )

        return jsonify({
            "predictions": predictions,
            "shap_summary": shap_summary,
            "shap_features": shap_features,
            "explanation": explanation
        })

    except Exception as e:
        print("\n" + "="*70)
        print("ERROR IN /predict")
        print("="*70)
        print(traceback.format_exc())
        print("="*70 + "\n")

        return jsonify({"error": str(e)}), 500


@app.route("/upload-report", methods=["POST"])
def upload_report():
    try:
        file = request.files["file"]
        filename = file.filename.lower()

        upload_dir = "uploads/reports"
        os.makedirs(upload_dir, exist_ok=True)

        file_path = os.path.join(upload_dir, filename)
        file.save(file_path)

        # -------- Parse document --------
        if filename.endswith(".txt"):
            extracted_values = parse_txt_report(file_path)

        elif filename.endswith(".pdf"):
            extracted_values = parse_pdf_report(file_path)

        elif filename.endswith(".csv"):
            extracted_values = parse_csv_report(file_path)

        else:
            return jsonify({"error": "Unsupported file format. Please upload .txt, .pdf, or .csv files."}), 400

        return jsonify({
            "extracted_values": extracted_values
        })

    except Exception as e:
        print(f"\n{'='*70}")
        print("ERROR IN /upload-report")
        print(f"{'='*70}")
        print(traceback.format_exc())
        print(f"{'='*70}\n")
        return jsonify({"error": str(e)}), 500


# =================================================
# RUN SERVER
# =================================================
if __name__ == "__main__":
    app.run(debug=True)
