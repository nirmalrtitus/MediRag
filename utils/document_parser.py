import re
import pandas as pd
from pdfminer.high_level import extract_text

# -------------------------------------------------
# Feature aliases (FULL NAME + SHORT FORM)
# -------------------------------------------------
FEATURE_PATTERNS = {
    "sg": r"(specific\s*gravity|\(sg\)|sg)",
    "al": r"(albumin|\(al\)|al)",
    "su": r"(sugar|\(su\)|su)",
    "sod": r"(sodium|\(sod\)|sod)",
    "pot": r"(potassium|\(pot\)|pot)",

    "age": r"(age)",
    "bmi": r"(bmi)",
    "systolic_bp": r"(systolic\s*bp)",
    "diastolic_bp": r"(diastolic\s*bp)",

    "hgb": r"(hgb|hemoglobin)",
    "rbc_count": r"(rbc\s*count)",
    "hct": r"(hct|hematocrit)",
    "mcv": r"(mcv)",
    "mch": r"(mch)",
    "mchc": r"(mchc)",
    "wbc": r"(wbc)",
    "plt": r"(plt|platelets)",

    "ferritin": r"(ferritin)",
    "tibc": r"(tibc)",

    "sc": r"(serum\s*creatinine|sc)",
    "egfr": r"(egfr)",
    "bu": r"(blood\s*urea|bu)",

    "calcium": r"(calcium)",
    "phosphate": r"(phosphate)",

    "alt": r"(alt)",
    "ast": r"(ast)",
    "ggt": r"(ggt)",

    "cholesterol": r"(cholesterol)",
    "ldl": r"(ldl)",
    "hdl": r"(hdl)",
    "triglycerides": r"(triglycerides)",

    "glucose": r"(glucose)",
    "crp": r"(crp)",
    "aldosterone": r"(aldosterone)"
}

# -------------------------------------------------
# Generic extractor
# -------------------------------------------------
def extract_values_from_text(text):
    extracted = {}

    for feature, name_pattern in FEATURE_PATTERNS.items():
        # Match: Name (optional bracket) : number
        # Group 1: feature name, Group 2: numeric value
        regex = rf"{name_pattern}\s*(?:\([^)]*\))?\s*[:\-]?\s*([0-9]+(?:\.[0-9]+)?)"
        match = re.search(regex, text, re.IGNORECASE)

        if match:
            try:
                # Get the LAST group which is the numeric value
                extracted[feature] = float(match.group(match.lastindex))
            except (ValueError, AttributeError):
                pass  # safely ignore conversion errors

    return extracted

# -------------------------------------------------
# TXT parser
# -------------------------------------------------
def parse_txt_report(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    return extract_values_from_text(text)

# -------------------------------------------------
# PDF parser
# -------------------------------------------------
def parse_pdf_report(file_path):
    text = extract_text(file_path)
    return extract_values_from_text(text)

# -------------------------------------------------
# CSV parser
# -------------------------------------------------
def parse_csv_report(file_path):
    df = pd.read_csv(file_path)
    extracted = {}

    for col in df.columns:
        col_clean = col.lower().strip().replace(" ", "_")
        if col_clean in FEATURE_PATTERNS:
            extracted[col_clean] = float(df[col].iloc[0])

    return extracted
