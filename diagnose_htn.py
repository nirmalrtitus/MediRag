import joblib, pandas as pd, numpy as np, sys
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, accuracy_score

fn = joblib.load('models/feature_names.pkl')
m  = joblib.load('models/hypertension_rf_model.pkl')
df = pd.read_csv('data/master_dataset.csv')

le = LabelEncoder()
for col in ['gender', 'smoking_status', 'physical_activity_level']:
    le.fit(df[col].dropna())
    df[col] = le.fit_transform(df[col])

df.fillna(df.median(numeric_only=True), inplace=True)
label_cols = [c for c in ['ckd_label','anemia_label','hypertension_label','nafld_label','diabetes','diabetes_label'] if c in df.columns]
X = df.drop(columns=label_cols)
y = df['hypertension_label']

out = []
out.append("DATA DISTRIBUTION")
out.append(f"Total rows: {len(df)}")
out.append(f"HTN=1: {(y==1).sum()}, HTN=0: {(y==0).sum()}")

out.append("SYSTOLIC BP - HTN=1 patients")
out.append(f"  min={X[y==1]['systolic_bp'].min():.1f}")
out.append(f"  max={X[y==1]['systolic_bp'].max():.1f}")
out.append(f"  mean={X[y==1]['systolic_bp'].mean():.1f}")
out.append(f"  median={X[y==1]['systolic_bp'].median():.1f}")
out.append("SYSTOLIC BP - HTN=0 patients")
out.append(f"  min={X[y==0]['systolic_bp'].min():.1f}")
out.append(f"  max={X[y==0]['systolic_bp'].max():.1f}")
out.append(f"  mean={X[y==0]['systolic_bp'].mean():.1f}")
out.append(f"  median={X[y==0]['systolic_bp'].median():.1f}")

out.append("TEST with user values")
test = {f: 0.0 for f in fn}
test.update({
    'age': 60, 'gender': 1, 'bmi': 30.0,
    'systolic_bp': 150, 'diastolic_bp': 95,
    'crp': 4.5, 'cholesterol': 220, 'ldl': 145,
    'hdl': 40, 'triglycerides': 180, 'glucose': 105,
    'hgb': 14.5, 'rbc_count': 5.0, 'hct': 43.0,
    'egfr': 75.0, 'sc': 1.1, 'sod': 142, 'pot': 4.2,
    'alt': 35, 'ferritin': 90, 'aldosterone': 160,
    'smoking_status': 0, 'physical_activity_level': 1
})
df_test = pd.DataFrame([test])
proba = m.predict_proba(df_test)[0]
out.append(f"  P(Low)={proba[0]:.4f} P(High)={proba[1]:.4f}")
out.append(f"  Verdict: {'HIGH RISK' if proba[1]>=0.5 else 'LOW RISK'}")

out.append("SWEEP SYSTOLIC BP")
for sbp in [120, 130, 140, 150, 160, 170, 180, 190, 200, 220, 240]:
    test2 = test.copy()
    test2['systolic_bp'] = sbp
    p = m.predict_proba(pd.DataFrame([test2]))[0][1]
    out.append(f"  sbp={sbp}: P(HTN)={p:.4f} -> {'HIGH' if p>=0.5 else 'low'}")

out.append("MEDIAN OF HTN=1 PATIENTS")
med = X[y==1].median()
df_med = med.to_frame().T
proba_med = m.predict_proba(df_med)[0]
out.append(f"  P(HTN)={proba_med[1]:.4f}")
for f in ['systolic_bp','diastolic_bp','crp','bmi','age']:
    out.append(f"  {f}={med[f]:.2f}")

out.append("MODEL PERFORMANCE on training data")
y_pred_proba = m.predict_proba(X)[:,1]
out.append(f"  AUC={roc_auc_score(y, y_pred_proba):.4f}")
y_pred = (y_pred_proba >= 0.5).astype(int)
out.append(f"  Accuracy={accuracy_score(y, y_pred):.4f}")
out.append(f"  Predicted HTN=1: {y_pred.sum()}, Actual HTN=1: {(y==1).sum()}")

# What threshold triggers High Risk?
out.append("MIN P(HTN) in actual HTN=1 patients")
htn_proba = m.predict_proba(X[y==1])[:,1]
out.append(f"  min={htn_proba.min():.4f}, max={htn_proba.max():.4f}, mean={htn_proba.mean():.4f}")

with open('diag2.txt','w',encoding='ascii',errors='replace') as f:
    f.write('\n'.join(out))
print("done")
