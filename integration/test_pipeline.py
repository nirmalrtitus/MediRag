import sys
import os

# Ensure project root is in path for running this test script directly if needed
# (Though integration.medirag_pipeline import suggests running from root)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from integration.medirag_pipeline import meditrag_predict


# Sample patient input (must match CKD features)
patient_data = {
    "age": 48,
    "bp": 80,
    "sg": 1.02,
    "al": 1,
    "su": 0,
    "bgr": 140,
    "bu": 45,
    "sc": 2.1,
    "sod": 135,
    "pot": 4.8,
    "hemo": 10.2,
    "pcv": 32,
    "wc": 8000,
    "rc": 4.2,
    "rbc": 1,
    "pc": 1,
    "pcc": 0,
    "ba": 0,
    "htn": 1,
    "dm": 0,
    "cad": 0,
    "appet": 1,
    "pe": 0,
    "ane": 1
}

try:
    output = meditrag_predict(patient_data)

    print("\n🧠 MediRAG Integrated Output:\n")
    print(output)
except Exception as e:
    print(f"Error during execution: {e}")
    # Print full traceback for debugging
    import traceback
    traceback.print_exc()
