"""
LLM-based Explanation Generator for MediRAG
------------------------------------------
Generates a dynamic, data-driven medical explanation using the actual
prediction results and SHAP feature importance (not a static template).

NOTE:
- Can be upgraded to OpenAI / LLaMA / any local LLM in the future.
"""

# Human-readable display names for diseases
DISEASE_LABELS = {
    "CKD": "Chronic Kidney Disease (CKD)",
    "ANEMIA": "Anemia",
    "HYPERTENSION": "Hypertension",
    "NAFLD": "Non-Alcoholic Fatty Liver Disease (NAFLD)",
    "DIABETES": "Type 2 Diabetes",
}

# Human-readable display names for clinical features
FEATURE_LABELS = {
    "age": "Age",
    "gender": "Gender",
    "bmi": "BMI (Body Mass Index)",
    "systolic_bp": "Systolic Blood Pressure",
    "diastolic_bp": "Diastolic Blood Pressure",
    "hgb": "Hemoglobin (HGB)",
    "rbc_count": "RBC Count",
    "hct": "Hematocrit (HCT)",
    "mcv": "MCV",
    "mch": "MCH",
    "mchc": "MCHC",
    "wbc": "White Blood Cell Count",
    "plt": "Platelet Count",
    "ferritin": "Ferritin",
    "tibc": "TIBC",
    "sc": "Serum Creatinine",
    "egfr": "eGFR",
    "bu": "Blood Urea",
    "sod": "Sodium",
    "pot": "Potassium",
    "calcium": "Calcium",
    "phosphate": "Phosphate",
    "sg": "Urine Specific Gravity",
    "al": "Albumin",
    "su": "Urine Sugar",
    "alt": "ALT (Liver Enzyme)",
    "ast": "AST (Liver Enzyme)",
    "ggt": "GGT (Liver Enzyme)",
    "cholesterol": "Total Cholesterol",
    "ldl": "LDL (Bad Cholesterol)",
    "hdl": "HDL (Good Cholesterol)",
    "triglycerides": "Triglycerides",
    "glucose": "Blood Glucose",
    "crp": "CRP (Inflammation Marker)",
    "aldosterone": "Aldosterone",
    "smoking_status": "Smoking Status",
    "physical_activity_level": "Physical Activity Level",
}

# Disease-specific preventive advice
PREVENTIVE_ADVICE = {
    "CKD": "Stay well-hydrated, limit salt and protein intake, avoid nephrotoxic medications, and monitor kidney function regularly.",
    "ANEMIA": "Increase iron-rich foods (spinach, red meat, legumes), consider B12/folate supplements if needed, and get regular blood tests.",
    "HYPERTENSION": "Reduce sodium intake, exercise 30 min/day, limit alcohol, manage stress, and monitor blood pressure daily.",
    "NAFLD": "Maintain a healthy weight, avoid alcohol, reduce saturated fats and refined sugars, and exercise regularly.",
    "DIABETES": "Monitor blood glucose regularly, limit sugar and refined carbs, exercise daily, and maintain a healthy weight.",
}


def _readable_feature(raw_name: str) -> str:
    return FEATURE_LABELS.get(raw_name.lower(), raw_name.replace("_", " ").title())


def generate_final_explanation(
    predictions: dict,
    shap_features: dict,
    medical_history: str
) -> str:
    """
    Generates a dynamic, data-driven explanation from actual predictions
    and signed SHAP feature importance values.
    """

    lines = []
    lines.append("=== Medical AI Explanation Summary ===\n")

    # ── Medical History context ───────────────────────────────────────────
    if medical_history and medical_history.strip():
        lines.append("📋 Patient Medical History:")
        lines.append(f"   {medical_history.strip()}\n")

    # ── Per-disease breakdown ─────────────────────────────────────────────
    high_risk_diseases = []

    for disease, risk in predictions.items():
        label = DISEASE_LABELS.get(disease, disease)
        risk_emoji = "🔴" if risk == "High Risk" else "🟢"
        lines.append(f"{risk_emoji} {label}: {risk}")

        if risk == "High Risk":
            high_risk_diseases.append(disease)

        # SHAP feature drivers
        features = shap_features.get(disease, [])
        if features:
            positive = [f for f in features if f["shap_value"] > 0]
            negative = [f for f in features if f["shap_value"] < 0]

            if positive:
                names = ", ".join(
                    _readable_feature(f["feature"]) for f in positive[:3]
                )
                lines.append(f"   ↑ Risk increased by: {names}")

            if negative:
                names = ", ".join(
                    _readable_feature(f["feature"]) for f in negative[:2]
                )
                lines.append(f"   ↓ Risk reduced by: {names}")

        lines.append("")

    # ── Preventive advice for high-risk diseases ──────────────────────────
    if high_risk_diseases:
        lines.append("💡 Preventive Recommendations:")
        for disease in high_risk_diseases:
            label = DISEASE_LABELS.get(disease, disease)
            advice = PREVENTIVE_ADVICE.get(disease, "Consult a healthcare professional.")
            lines.append(f"   • {label}: {advice}")
        lines.append("")

    # ── General advice ────────────────────────────────────────────────────
    lines.append(
        "⚕️  General Advice: Maintain regular checkups, eat a balanced diet, "
        "exercise consistently, and consult a qualified physician for personalised guidance.\n"
    )
    lines.append(
        "⚠️  DISCLAIMER: This AI analysis is for informational purposes only "
        "and does NOT replace professional medical diagnosis or treatment."
    )

    return "\n".join(lines)


# -----------------------------
# Quick test
# -----------------------------
if __name__ == "__main__":
    predictions = {
        "CKD": "Low Risk",
        "ANEMIA": "High Risk",
        "HYPERTENSION": "High Risk",
        "NAFLD": "Low Risk",
        "DIABETES": "High Risk",
    }

    shap_features = {
        "CKD": [{"feature": "egfr", "value": 85.0, "shap_value": -0.12}],
        "ANEMIA": [
            {"feature": "hgb", "value": 8.5, "shap_value": 0.34},
            {"feature": "ferritin", "value": 6.0, "shap_value": 0.28},
        ],
        "HYPERTENSION": [
            {"feature": "systolic_bp", "value": 155, "shap_value": 0.41},
            {"feature": "bmi", "value": 29.5, "shap_value": 0.2},
        ],
        "NAFLD": [{"feature": "alt", "value": 30.0, "shap_value": -0.05}],
        "DIABETES": [
            {"feature": "glucose", "value": 210, "shap_value": 0.52},
            {"feature": "bmi", "value": 29.5, "shap_value": 0.18},
        ],
    }

    medical_history = "Smoker for 10 years. Family history of diabetes."

    result = generate_final_explanation(predictions, shap_features, medical_history)
    print(result)
