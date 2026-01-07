import pandas as pd
import numpy as np
import os

# ===============================
# PATH CONFIGURATION (SAFE)
# ===============================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "ckd.csv")
OUT_PATH = os.path.join(BASE_DIR, "data", "processed", "ckd_processed.csv")

# ===============================
# LOAD DATASET
# ===============================
df = pd.read_csv(RAW_PATH)

# ===============================
# DROP IRRELEVANT COLUMN
# ===============================
if 'id' in df.columns:
    df.drop(columns=['id'], inplace=True)

# ===============================
# HANDLE MISSING SYMBOLS
# ===============================
df.replace("?", np.nan, inplace=True)

# ===============================
# NUMERIC COLUMNS
# ===============================
numeric_cols = [
    'age', 'bp', 'sg', 'al', 'su',
    'bgr', 'bu', 'sc', 'sod', 'pot',
    'hemo', 'pcv', 'wc', 'rc'
]

# Convert to numeric safely
for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Fill numeric missing values with median
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

# ===============================
# CATEGORICAL ENCODING
# ===============================
categorical_map = {
    'rbc': {'normal': 1, 'abnormal': 0},
    'pc': {'normal': 1, 'abnormal': 0},
    'pcc': {'present': 1, 'notpresent': 0},
    'ba': {'present': 1, 'notpresent': 0},
    'htn': {'yes': 1, 'no': 0},
    'dm': {'yes': 1, 'no': 0},
    'cad': {'yes': 1, 'no': 0},
    'appet': {'good': 1, 'poor': 0},
    'pe': {'yes': 1, 'no': 0},
    'ane': {'yes': 1, 'no': 0}
}

for col, mapping in categorical_map.items():
    if col in df.columns:
        df[col] = df[col].map(mapping)

# Fill remaining categorical NaNs with mode
df.fillna(df.mode().iloc[0], inplace=True)

# ===============================
# TARGET ENCODING (IMPORTANT)
# ===============================
df['classification'] = df['classification'].str.strip().str.lower()
df['classification'] = df['classification'].map({
    'ckd': 1,
    'notckd': 0
})

# 🔴 CRITICAL FIX: REMOVE NaN TARGET ROWS
df = df.dropna(subset=['classification'])

# ===============================
# SAVE PROCESSED DATA
# ===============================
df.to_csv(OUT_PATH, index=False)

print("✅ CKD dataset preprocessing completed successfully")
print("📁 Saved at:", OUT_PATH)
