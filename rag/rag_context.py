def build_rag_context(predictions, shap_summary, medical_history):
    """
    Combines model output, SHAP explanation, and user medical history
    """

    context = f"""
Patient Medical History:
{medical_history}

Predicted Diseases:
{predictions}

Important Clinical Factors (SHAP):
{shap_summary}
"""
    return context
