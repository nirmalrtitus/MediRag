import sys
import os

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from rag.vector_store import add_patient_context
from rag.retriever import retrieve_context

# Add patient history
add_patient_context(
    patient_id=1,
    text="Patient has hypertension and elevated creatinine levels. On ACE inhibitors."
)

# Query
query = "kidney disease risk with high creatinine"
context = retrieve_context(query)

print("🔍 Retrieved Context:")
print(context)
