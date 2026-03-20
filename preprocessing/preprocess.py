import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

df = pd.read_csv("../data/master_dataset.csv")

# Encode categorical columns
categorical_cols = ["gender", "smoking_status", "physical_activity_level"]
encoder = LabelEncoder()

for col in categorical_cols:
    df[col] = encoder.fit_transform(df[col])

# Handle missing values
df.fillna(df.median(numeric_only=True), inplace=True)

# ✅ Correct label list (EDIT diabetes column name here)
label_cols = [
    "ckd_label",
    "anemia_label",
    "hypertension_label",
    "nafld_label",
    "diabetes"   # <-- change if name is different
]

# Separate features and labels
features = df.drop(columns=label_cols)
labels = df[label_cols]

# Scale features
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

print("✅ Preprocessing completed successfully")
