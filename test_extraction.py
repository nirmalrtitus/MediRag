"""
Test script to verify document parser extraction
"""
import sys
sys.path.append('d:/MediRAG2')

from utils.document_parser import extract_values_from_text

# Sample medical report text
test_text = """
Patient Medical Report
=====================

Basic Information:
Age: 45
BMI: 28.5

Vital Signs:
Systolic BP: 140
Diastolic BP: 90

Blood Tests:
Hemoglobin (HGB): 13.5
RBC Count: 4.5
Hematocrit (HCT): 40.2
MCV: 88.5
MCH: 29.8
MCHC: 33.5
WBC: 7.2
Platelets (PLT): 250000
Ferritin: 85.0
TIBC: 350.0

Kidney Function:
Serum Creatinine (SC): 1.2
eGFR: 75.0
Blood Urea (BU): 18.5
Sodium (SOD): 140.0
Potassium (POT): 4.2
Calcium: 9.5
Phosphate: 3.8

Liver Function:
ALT: 35.0
AST: 28.0
GGT: 42.0

Metabolic Panel:
Cholesterol: 220.0
LDL: 140.0
HDL: 45.0
Triglycerides: 175.0
Glucose: 105.0

Other Markers:
CRP: 2.5
Aldosterone: 12.0
"""

print("Testing extraction...")
print("=" * 70)

extracted = extract_values_from_text(test_text)

print(f"\nExtracted {len(extracted)} values:")
print("=" * 70)

for key, value in sorted(extracted.items()):
    print(f"{key:20s} = {value}")

print("\n" + "=" * 70)
print(f"Total fields extracted: {len(extracted)}")
