import numpy as np
import pandas as pd
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, 
    f1_score, 
    precision_recall_curve, 
    auc, 
    confusion_matrix,
    roc_auc_score
)
from imblearn.over_sampling import BorderlineSMOTE

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from pytorch_tabnet.tab_model import TabNetClassifier
import torch

data_dir = Path("data")
models_dir = Path("models")
models_dir.mkdir(exist_ok=True)

print("=" * 70)
print("[+] Loading Cleaned STATS19 Dataset...")
df = pd.read_parquet(data_dir / "processed_collision_dataset.parquet")
print(f"Total Records: {df.shape[0]}, Features: {df.shape[1]}")

# -------------------------------------------------------------
# 1. Feature & Target Segregation
# -------------------------------------------------------------
# Target: binary_high_risk (1: Fatal/Serious, 0: Slight)
target_col = 'binary_high_risk'
drop_cols = ['target_severity', 'binary_high_risk']

X = df.drop(columns=[c for c in drop_cols if c in df.columns])
y = df[target_col]

print(f"\nTarget Class Distribution:")
print(y.value_counts(normalize=True).round(4) * 100)

# Stratified Train/Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\nTrain set: {X_train.shape[0]} | Test set: {X_test.shape[0]}")

# -------------------------------------------------------------
# 2. Scaling (for linear models & TabNet)
# -------------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, models_dir / "feature_scaler.joblib")

# -------------------------------------------------------------
# 3. Borderline-SMOTE Resampling (Train set only)
# -------------------------------------------------------------
print("\n[+] Applying Borderline-SMOTE to Training Data...")
bsmote = BorderlineSMOTE(random_state=42, sampling_strategy=0.5) # Balance minority up to 1:2 ratio
X_train_res, y_train_res = bsmote.fit_resample(X_train, y_train)
print(f"After Borderline-SMOTE shape: {X_train_res.shape}")
print(f"Resampled Class counts:\n{y_train_res.value_counts()}")

# Compute scale_pos_weight for boosters
neg_count = (y_train == 0).sum()
pos_count = (y_train == 1).sum()
scale_pos_weight = neg_count / pos_count
print(f"\nComputed Cost-Sensitive Positive Weight: {scale_pos_weight:.2f}")

# -------------------------------------------------------------
# 4. Model Training & Evaluation Suite
# -------------------------------------------------------------
results = {}
trained_models = {}

def evaluate_predictions(y_true, y_pred, y_prob, model_name):
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(recall, precision)
    f1_macro = f1_score(y_true, y_pred, average='macro')
    roc_auc = roc_auc_score(y_true, y_prob)
    
    print(f"\n--- {model_name} Evaluation ---")
    print(f"PR-AUC (Primary Metric): {pr_auc:.4f}")
    print(f"ROC-AUC:                 {roc_auc:.4f}")
    print(f"F1-Macro:                {f1_macro:.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    
    return {
        'PR-AUC': pr_auc,
        'ROC-AUC': roc_auc,
        'F1-Macro': f1_macro
    }

# --- Model 1: Baseline (Logistic Regression) ---
print("\n[+] Training Baseline: Logistic Regression...")
lr = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)
y_prob_lr = lr.predict_proba(X_test_scaled)[:, 1]
results['Logistic Regression'] = evaluate_predictions(y_test, y_pred_lr, y_prob_lr, "Logistic Regression")
trained_models['Logistic Regression'] = lr

# --- Model 2: XGBoost ---
print("\n[+] Training XGBoost (Cost-Sensitive)...")
xgb_clf = xgb.XGBClassifier(
    n_estimators=250,
    max_depth=6,
    learning_rate=0.05,
    scale_pos_weight=scale_pos_weight,
    eval_metric='logloss',
    random_state=42,
    tree_method='hist'
)
xgb_clf.fit(X_train, y_train)
y_pred_xgb = xgb_clf.predict(X_test)
y_prob_xgb = xgb_clf.predict_proba(X_test)[:, 1]
results['XGBoost'] = evaluate_predictions(y_test, y_pred_xgb, y_prob_xgb, "XGBoost")
trained_models['XGBoost'] = xgb_clf

# --- Model 3: LightGBM ---
print("\n[+] Training LightGBM...")
lgb_clf = lgb.LGBMClassifier(
    n_estimators=250,
    learning_rate=0.05,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    verbose=-1
)
lgb_clf.fit(X_train, y_train)
y_pred_lgb = lgb_clf.predict(X_test)
y_prob_lgb = lgb_clf.predict_proba(X_test)[:, 1]
results['LightGBM'] = evaluate_predictions(y_test, y_pred_lgb, y_prob_lgb, "LightGBM")
trained_models['LightGBM'] = lgb_clf

# --- Model 4: CatBoost ---
print("\n[+] Training CatBoost...")
cat_clf = CatBoostClassifier(
    iterations=250,
    learning_rate=0.05,
    scale_pos_weight=scale_pos_weight,
    random_seed=42,
    verbose=0
)
cat_clf.fit(X_train, y_train)
y_pred_cat = cat_clf.predict(X_test)
y_prob_cat = cat_clf.predict_proba(X_test)[:, 1]
results['CatBoost'] = evaluate_predictions(y_test, y_pred_cat, y_prob_cat, "CatBoost")
trained_models['CatBoost'] = cat_clf

# --- Model 5: TabNet (Deep Tabular Neural Network) ---
print("\n[+] Training PyTorch TabNet...")
tabnet_clf = TabNetClassifier(
    n_d=16, n_a=16, n_steps=3,
    gamma=1.3, lambda_sparse=1e-4,
    optimizer_fn=torch.optim.Adam,
    optimizer_params=dict(lr=2e-2),
    mask_type='sparsemax',
    seed=42,
    verbose=0
)
tabnet_clf.fit(
    X_train_scaled, y_train.values,
    eval_set=[(X_test_scaled, y_test.values)],
    eval_metric=['auc'],
    max_epochs=20,
    patience=5,
    batch_size=1024,
    virtual_batch_size=128
)
y_pred_tab = tabnet_clf.predict(X_test_scaled)
y_prob_tab = tabnet_clf.predict_proba(X_test_scaled)[:, 1]
results['TabNet'] = evaluate_predictions(y_test, y_pred_tab, y_prob_tab, "TabNet")
trained_models['TabNet'] = tabnet_clf

# -------------------------------------------------------------
# 5. Model Comparison Summary & Checkpointing
# -------------------------------------------------------------
print("=" * 70)
print("[+] FINAL MODEL BENCHMARKING SUMMARY TABLE")
summary_df = pd.DataFrame(results).T.sort_values(by='PR-AUC', ascending=False)
print(summary_df)
summary_df.to_csv(models_dir / "benchmark_summary.csv")

best_model_name = summary_df.index[0]
print(f"\n🏆 Champion Model Selected: {best_model_name}")

# Save champion model metadata and object
best_model_obj = trained_models[best_model_name]
joblib.dump(best_model_obj, models_dir / "champion_model.joblib")
joblib.dump(X.columns.tolist(), models_dir / "feature_names.joblib")

print(f"[+] Exported Champion Model & Feature Metadata to 'models/' folder.")
print("=" * 70)