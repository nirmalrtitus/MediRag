import pandas as pd
import os

# Define paths
input_path = "data/raw/anemia.csv"
output_path = "data/processed/anemia_processed.csv"

# Ensure directories exist
os.makedirs(os.path.dirname(output_path), exist_ok=True)

if not os.path.exists(input_path):
    print(f"Error: {input_path} not found. Please place the dataset in data/raw/")
    exit(1)

# Load dataset
df = pd.read_csv(input_path)

# Fill missing values with mean
# Note: select_dtypes needed to avoid warning if there are non-numeric columns, 
# though anemia dataset is usually all numeric. Added for safety.
numeric_cols = df.select_dtypes(include=['number']).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

# Save processed dataset
df.to_csv(output_path, index=False)

print("✅ Anemia dataset preprocessing completed successfully")
