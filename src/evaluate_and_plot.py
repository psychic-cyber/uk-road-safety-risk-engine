import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib
import shap
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
    auc,
    roc_auc_score,
    f1_score
)

# Styling for academic publication
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11

data_dir = Path("data")
models_dir = Path("models")
fig_dir = Path("reports/figures")
fig_dir.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("[+] RUNNING RIGOROUS TEST SET EVALUATION & GENERATING FIGURES")
print("=" * 70)

# 1. Load Data & Prepare Stratified Hold-Out Test Split
df = pd.read_parquet(data_dir / "processed_collision_dataset.parquet")
target_col = 'binary_high_risk'
feature_names = joblib.load(models_dir / "feature_names.joblib")

X = df[feature_names]
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"[+] Loaded Test Set: {X_test.shape[0]} unseen collision incidents.")

# Load Champion Model & Scaler
model = joblib.load(models_dir / "champion_model.joblib")
scaler = joblib.load(models_dir / "feature_scaler.joblib")

# Predictions on Test Data
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = model.predict(X_test)

# -------------------------------------------------------------
# GRAPH 1: Normalized Confusion Matrix Heatmap
# -------------------------------------------------------------
print("\n[+] Generating Figure 1: Test Set Confusion Matrix Heatmap...")
cm = confusion_matrix(y_test, y_pred)
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

plt.figure(figsize=(7, 6))
sns.heatmap(
    cm_norm, annot=True, fmt='.2f', cmap='Blues', cbar=True,
    xticklabels=['Predicted Slight (0)', 'Predicted High-Risk (1)'],
    yticklabels=['Actual Slight (0)', 'Actual High-Risk (1)'],
    annot_kws={'size': 14, 'weight': 'bold'}
)
plt.title('Test Set Confusion Matrix (% Normalized)\nChampion CatBoost Classifier', fontsize=13, weight='bold', pad=15)
plt.ylabel('Actual Ground Truth', fontsize=12)
plt.xlabel('Model Prediction', fontsize=12)
plt.tight_layout()
cm_path = fig_dir / "figure1_confusion_matrix.png"
plt.savefig(cm_path, dpi=300)
plt.close()
print(f"    Saved: {cm_path}")

# -------------------------------------------------------------
# GRAPH 2: Precision-Recall Curve (Primary Metric for Imbalance)
# -------------------------------------------------------------
print("\n[+] Generating Figure 2: Precision-Recall Curve...")
precision, recall, _ = precision_recall_curve(y_test, y_prob)
pr_auc = auc(recall, precision)
baseline_ratio = y_test.sum() / len(y_test)

plt.figure(figsize=(8, 6))
plt.plot(recall, precision, color='#1f77b4', lw=2.5, label=f'CatBoost (PR-AUC = {pr_auc:.4f})')
plt.axhline(y=baseline_ratio, color='red', linestyle='--', lw=1.8, label=f'No-Skill Baseline ({baseline_ratio:.2f})')
plt.title('Precision-Recall Curve on Hold-Out Test Set\n(Imbalanced Severity Distribution)', fontsize=13, weight='bold', pad=15)
plt.xlabel('Recall (Detection Rate of High-Risk Crashes)', fontsize=12)
plt.ylabel('Precision (True High-Risk / Total Alarmed)', fontsize=12)
plt.ylim([0.0, 1.05])
plt.xlim([0.0, 1.0])
plt.legend(loc='upper right', frameon=True)
plt.tight_layout()
pr_path = fig_dir / "figure2_pr_curve.png"
plt.savefig(pr_path, dpi=300)
plt.close()
print(f"    Saved: {pr_path}")

# -------------------------------------------------------------
# GRAPH 3: ROC Curve (Receiver Operating Characteristic)
# -------------------------------------------------------------
print("\n[+] Generating Figure 3: Receiver Operating Characteristic (ROC) Curve...")
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = roc_auc_score(y_test, y_prob)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='#2ca02c', lw=2.5, label=f'CatBoost (ROC-AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1.5, label='Random Chance (AUC = 0.5000)')
plt.title('ROC Curve on Hold-Out Test Set', fontsize=13, weight='bold', pad=15)
plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
plt.ylabel('True Positive Rate (Sensitivity / Recall)', fontsize=12)
plt.ylim([0.0, 1.05])
plt.xlim([0.0, 1.0])
plt.legend(loc='lower right', frameon=True)
plt.tight_layout()
roc_path = fig_dir / "figure3_roc_curve.png"
plt.savefig(roc_path, dpi=300)
plt.close()
print(f"    Saved: {roc_path}")

# -------------------------------------------------------------
# GRAPH 4 & 5: Explainable AI — SHAP Beeswarm & Bar Plots
# -------------------------------------------------------------
print("\n[+] Generating Figures 4 & 5: TreeSHAP Interpretability Visualizations...")
explainer = joblib.load(models_dir / "shap_explainer.joblib")
X_sample = X_test.sample(n=1000, random_state=42)
shap_values = explainer(X_sample)

# Beeswarm Plot
plt.figure(figsize=(10, 7))
shap.plots.beeswarm(shap_values, max_display=15, show=False)
plt.title('TreeSHAP Global Feature Attribution (Beeswarm Plot)\nImpact on Fatal/Serious Collision Risk', fontsize=13, weight='bold', pad=15)
plt.tight_layout()
beeswarm_path = fig_dir / "figure4_shap_beeswarm.png"
plt.savefig(beeswarm_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"    Saved: {beeswarm_path}")

# Bar Plot
plt.figure(figsize=(9, 6))
shap.plots.bar(shap_values, max_display=15, show=False)
plt.title('Top 15 Mean Absolute SHAP Risk Drivers', fontsize=13, weight='bold', pad=15)
plt.tight_layout()
bar_path = fig_dir / "figure5_shap_feature_importance.png"
plt.savefig(bar_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"    Saved: {bar_path}")

# -------------------------------------------------------------
# 6. Export Test Classification Report to Markdown/CSV
# -------------------------------------------------------------
print("\n[+] Generating Rigorous Test Classification Report...")
report_dict = classification_report(
    y_test, y_pred, 
    target_names=['Slight (Class 0)', 'Serious/Fatal (Class 1)'],
    output_dict=True
)
report_df = pd.DataFrame(report_dict).T.round(4)
report_df.to_csv(fig_dir / "test_classification_report.csv")

print("\n" + "=" * 70)
print("FINAL TEST CLASSIFICATION METRICS (UNSEEN 20,305 ACCIDENTS):")
print("=" * 70)
print(report_df)
print("\n[✓] All 5 high-resolution thesis figures saved in 'reports/figures/'!")
print("=" * 70)