"""
Simple test to debug extraction
"""
import re

# Test a simple pattern
text = "Age: 45"
pattern = r"(age)\s*(?:\([^)]*\))?\s*[:\-]?\s*([0-9]+(?:\.[0-9]+)?)"
match = re.search(pattern, text, re.IGNORECASE)

if match:
    print(f"Match found: {match.groups()}")
    print(f"Value: {match.group(1)}")
else:
    print("No match found")

# Test with HGB
text2 = "Hemoglobin (HGB): 13.5"
pattern2 = r"(hgb|hemoglobin)\s*(?:\([^)]*\))?\s*[:\-]?\s*([0-9]+(?:\.[0-9]+)?)"
match2 = re.search(pattern2, text2, re.IGNORECASE)

if match2:
    print(f"\nHGB Match found: {match2.groups()}")
    print(f"Value: {match2.group(2)}")  # Note: group(2) for the number!
else:
    print("\nNo HGB match found")
