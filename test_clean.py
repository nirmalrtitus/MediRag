"""
Clean test to verify extraction values
"""
import sys
sys.path.append('d:/MediRAG2')

from utils.document_parser import extract_values_from_text

# Sample text
test_text = """
Age: 45
BMI: 28.5
Hemoglobin (HGB): 13.5
Serum Creatinine (SC): 1.2
eGFR: 75.0
Sodium (SOD): 140.0
"""

extracted = extract_values_from_text(test_text)

print("Extracted values:")
for key, value in sorted(extracted.items()):
    print(f"  {key}: {value}")

print(f"\nTotal: {len(extracted)} fields")
