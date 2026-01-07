from flask import Flask, render_template, request
import os
import sys

# --------------------------------------------------
# Ensure project root is in Python path
# --------------------------------------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
sys.path.append(BASE_DIR)

# --------------------------------------------------
# Import MediRAG pipelines
# --------------------------------------------------
from integration.medirag_pipeline import (
    meditrag_predict_ckd,
    meditrag_predict_anemia
)
from llm.explanation_generator import generate_explanation

# --------------------------------------------------
# Flask app configuration
# --------------------------------------------------
app = Flask(
    __name__,
    template_folder="ui/templates",
    static_folder="ui/static"
)

# --------------------------------------------------
# Routes
# --------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    explanation = None

    if request.method == "POST":
        disease = request.form.get("disease")

        # ================= CKD =================
        if disease == "ckd":
            patient_data = {
                "age": float(request.form["age"]),
                "bp": float(request.form["bp"]),
                "sg": float(request.form["sg"]),
                "al": float(request.form["al"]),
                "su": float(request.form["su"]),
                "bgr": float(request.form["bgr"]),
                "bu": float(request.form["bu"]),
                "sc": float(request.form["sc"]),
                "sod": float(request.form["sod"]),
                "pot": float(request.form["pot"]),
                "hemo": float(request.form["hemo"]),
                "pcv": float(request.form["pcv"]),
                "wc": float(request.form["wc"]),
                "rc": float(request.form["rc"]),
                "rbc": int(request.form["rbc"]),
                "pc": int(request.form["pc"]),
                "pcc": int(request.form["pcc"]),
                "ba": int(request.form["ba"]),
                "htn": int(request.form["htn"]),
                "dm": int(request.form["dm"]),
                "cad": int(request.form["cad"]),
                "appet": int(request.form["appet"]),
                "pe": int(request.form["pe"]),
                "ane": int(request.form["ane"])
            }

            result = meditrag_predict_ckd(patient_data)

            explanation = generate_explanation(
                prediction=result["prediction"],
                top_features=result["top_contributing_features"],
                patient_context=result["patient_context"]
            )

        # ================= ANEMIA =================
        elif disease == "anemia":
            anemia_data = {
                "Gender": int(request.form["gender"]),
                "Hemoglobin": float(request.form["hemoglobin"]),
                "MCH": float(request.form["mch"]),
                "MCHC": float(request.form["mchc"]),
                "MCV": float(request.form["mcv"])
            }

            result = meditrag_predict_anemia(anemia_data)

            explanation = generate_explanation(
                prediction=result["prediction"],
                top_features=result["top_contributing_features"],
                patient_context=result["patient_context"]
            )

    return render_template(
        "index.html",
        result=result,
        explanation=explanation
    )

# --------------------------------------------------
# Main
# --------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
