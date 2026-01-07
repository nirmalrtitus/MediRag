def generate_explanation(prediction, top_features, patient_context):
    """
    Generate disease-aware, human-readable explanations
    for CKD and Anemia predictions.
    """

    explanation = []

    # =================================================
    # Detect disease type from prediction label
    # =================================================
    is_ckd = prediction in ["CKD", "Not CKD"]
    is_anemia = prediction in ["Anemic", "Normal"]

    # =================================================
    # Prediction explanation
    # =================================================
    if is_ckd:
        if prediction == "CKD":
            explanation.append(
                "The system predicts a high risk of Chronic Kidney Disease (CKD)."
            )
        else:
            explanation.append(
                "The system predicts a low risk of Chronic Kidney Disease (CKD)."
            )

    elif is_anemia:
        if prediction == "Anemic":
            explanation.append(
                "The system predicts that the patient is likely to be anemic."
            )
        else:
            explanation.append(
                "The system predicts that the patient is not anemic."
            )

    # =================================================
    # SHAP-based feature explanation
    # =================================================
    explanation.append(
        "This prediction is mainly influenced by the following clinical factors:"
    )

    for item in top_features:
        feature = item["feature"]
        contribution = item["contribution"]

        if is_ckd:
            if contribution > 0:
                explanation.append(
                    f"- {feature} increased the risk of CKD."
                )
            else:
                explanation.append(
                    f"- {feature} reduced the risk of CKD."
                )

        elif is_anemia:
            if contribution > 0:
                explanation.append(
                    f"- {feature} contributed towards anemia risk."
                )
            else:
                explanation.append(
                    f"- {feature} contributed towards normal hemoglobin status."
                )

    # =================================================
    # Context explanation
    # =================================================
    if is_ckd:
        if patient_context and "No relevant" not in patient_context:
            explanation.append(
                "Relevant patient medical history was considered:"
            )
            explanation.append(f"- {patient_context}")
        else:
            explanation.append(
                "No prior patient medical history was available, so the explanation is based only on current clinical data."
            )

    elif is_anemia:
        explanation.append(
            "Historical patient context is not required for anemia prediction as it is primarily determined by current blood indices."
        )

    # =================================================
    # Safety disclaimer
    # =================================================
    explanation.append(
        "This result is intended for clinical decision support only. "
        "Please consult a qualified healthcare professional for confirmation."
    )

    return "\n".join(explanation)
