import numpy as np
import pandas as pd
from pathlib import Path
import joblib
import shap
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

data_dir = Path("data")
models_dir = Path("models")

print("=" * 65)
print("[+] Initializing TreeSHAP Explainability Engine...")

# Load Champion Model & Metadata
model = joblib.load(models_dir / "champion_model.joblib")
feature_names = joblib.load(models_dir / "feature_names.joblib")
print(f"[+] Loaded Model: {type(model).__name__}")
print(f"[+] Total Features: {len(feature_names)}")

# Load Processed Sample Data for Explanations
df = pd.read_parquet(data_dir / "processed_collision_dataset.parquet")
drop_cols = ['target_severity', 'binary_high_risk']
X = df.drop(columns=[c for c in drop_cols if c in df.columns])[feature_names]

# Sample 2000 instances for fast & robust SHAP computation
print("\n[+] Sampling 2,000 background points for TreeSHAP...")
X_sample = X.sample(n=2000, random_state=42)

# Compute TreeSHAP values
explainer = shap.TreeExplainer(model)
shap_values = explainer(X_sample)

print("[+] TreeSHAP values successfully computed.")

# -------------------------------------------------------------
# 1. Global Feature Importance Calculation
# -------------------------------------------------------------
mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
shap_importance = pd.DataFrame({
    'Feature': feature_names,
    'Mean_SHAP_Impact': mean_abs_shap
}).sort_values(by='Mean_SHAP_Impact', ascending=False).reset_index(drop=True)

print("\n" + "=" * 65)
print("[+] TOP 10 ACCIDENT SEVERITY RISK DRIVERS (GLOBAL SHAP):")
print("=" * 65)
for idx, row in shap_importance.head(10).iterrows():
    print(f" {idx+1:2d}. {row['Feature']:<25} | Impact Score: {row['Mean_SHAP_Impact']:.4f}")

# Save Global SHAP Importance Table
shap_importance.to_csv(models_dir / "shap_feature_importance.csv", index=False)

# -------------------------------------------------------------
# 2. Save SHAP Explainer Artifacts for Streamlit Dashboard
# -------------------------------------------------------------
print("\n[+] Serializing SHAP explainer objects for Streamlit integration...")
joblib.dump(explainer, models_dir / "shap_explainer.joblib")
# Save sample background for dashboard live explanation
X_sample.head(100).to_parquet(data_dir / "dashboard_sample_features.parquet", index=False)

print("[+] Saved 'models/shap_explainer.joblib'")
print("[+] Saved 'models/shap_feature_importance.csv'")
print("[+] Saved 'data/dashboard_sample_features.parquet'")
print("=" * 65)