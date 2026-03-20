"""
Hypertension model deep-debug script.
Run: python debug_hypertension.py
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# ── Load model and features ─────────────────────────────────────
m    = joblib.load("models/hypertension_rf_model.pkl")
feat = joblib.load("models/feature_names.pkl")

print("=" * 60)
print("FEATURE NAMES (training order)")
print("=" * 60)
for i, f in enumerate(feat):
    print(f"  {i:2d}: {f}")

# ── Feature importance ───────────────────────────────────────────
print("\n" + "=" * 60)
print("TOP FEATURE IMPORTANCES — HYPERTENSION MODEL")
print("=" * 60)
fi  = m.feature_importances_
idx = np.argsort(fi)[::-1]
for i in range(len(feat)):
    bar = "█" * int(fi[idx[i]] * 300)
    print(f"  {feat[idx[i]]:<30} {fi[idx[i]]:.5f}  {bar}")

# ── Dataset analysis ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("DATASET ANALYSIS")
print("=" * 60)
df = pd.read_csv("data/master_dataset.csv")
print("hypertension_label distribution:")
print(df["hypertension_label"].value_counts())

le = LabelEncoder()
for col in ["gender", "smoking_status", "physical_activity_level"]:
    if col in df.columns:
        print(f"\n{col} raw unique: {sorted(df[col].dropna().unique())}")
        le.fit(df[col].dropna())
        print(f"{col} LabelEncoder mapping: { {c: int(le.transform([c])[0]) for c in le.classes_} }")

# ── Test prediction ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("TEST PREDICTION — Typical hypertension patient")
print("=" * 60)

# Build a test using dataset medians for hypertension=1 patients
df_enc = df.copy()
for col in ["gender", "smoking_status", "physical_activity_level"]:
    if col in df_enc.columns:
        le.fit(df_enc[col].dropna())
        df_enc[col] = le.fit_transform(df_enc[col])
df_enc.fillna(df_enc.median(numeric_only=True), inplace=True)

label_cols = [c for c in ["ckd_label","anemia_label","hypertension_label","nafld_label","diabetes","diabetes_label"] if c in df_enc.columns]
X = df_enc.drop(columns=label_cols)

hyper_patients = X[df["hypertension_label"] == 1]
non_hyper      = X[df["hypertension_label"] == 0]

print("Median of hypertension=1 patients:")
test_sample = hyper_patients.median().to_frame().T
print(test_sample.to_string())

proba = m.predict_proba(test_sample)[0]
print(f"\nPrediction on median hypertension patient:")
print(f"  P(No Hypertension) = {proba[0]:.4f}")
print(f"  P(Hypertension)    = {proba[1]:.4f}")
print(f"  Verdict: {'HIGH RISK ⚠️' if proba[1] >= 0.5 else 'LOW RISK'}")

print("\nMedian of non-hypertension patients:")
test_nonhyper = non_hyper.median().to_frame().T
proba2 = m.predict_proba(test_nonhyper)[0]
print(f"  P(Hypertension)    = {proba2[1]:.4f}")
print(f"  Verdict: {'HIGH RISK ⚠️' if proba2[1] >= 0.5 else 'LOW RISK'}")

# ── Key feature differences ──────────────────────────────────────
print("\n" + "=" * 60)
print("KEY FEATURE MEAN: Hypertension=1 vs 0")
print("=" * 60)
top_feats = [feat[idx[i]] for i in range(min(20, len(feat)))]
for f in top_feats:
    if f in X.columns:
        m1 = hyper_patients[f].mean()
        m0 = non_hyper[f].mean()
        print(f"  {f:<30} hyper={m1:8.2f}  non={m0:8.2f}  diff={m1-m0:+.2f}")
