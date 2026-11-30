import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Publication styling
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11

models_dir = Path("models")
fig_dir = Path("reports/figures")
fig_dir.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("[+] GENERATING SUPPLEMENTARY THESIS FIGURES (FIGURES 6 & 7)")
print("=" * 70)

# -------------------------------------------------------------
# GRAPH 6: Multi-Model Benchmark Comparison
# -------------------------------------------------------------
print("\n[+] Generating Figure 6: Multi-Model Performance Comparison Bar Chart...")

benchmark_file = models_dir / "benchmark_summary.csv"
if benchmark_file.exists():
    df_bench = pd.read_csv(benchmark_file, index_col=0)
else:
    # Fallback to direct benchmark metrics
    df_bench = pd.DataFrame({
        'PR-AUC': [0.4515, 0.4512, 0.4502, 0.4297, 0.4159],
        'ROC-AUC': [0.6890, 0.6899, 0.6879, 0.6734, 0.6585],
        'F1-Macro': [0.6117, 0.6083, 0.6086, 0.5300, 0.5812]
    }, index=['CatBoost', 'LightGBM', 'XGBoost', 'TabNet', 'Logistic Regression'])

df_bench_reset = df_bench.reset_index().melt(id_vars='index', var_name='Metric', value_name='Score')
df_bench_reset.rename(columns={'index': 'Model'}, inplace=True)

plt.figure(figsize=(10, 6))
palette = {'PR-AUC': '#1f77b4', 'ROC-AUC': '#2ca02c', 'F1-Macro': '#ff7f0e'}

ax = sns.barplot(
    data=df_bench_reset, 
    x='Model', 
    y='Score', 
    hue='Metric', 
    palette=palette
)

plt.title('Multi-Model Comparative Performance Benchmarking', fontsize=14, weight='bold', pad=15)
plt.xlabel('Candidate Architecture', fontsize=12, labelpad=10)
plt.ylabel('Evaluation Score (0.0 to 1.0)', fontsize=12, labelpad=10)
plt.ylim(0, 0.85)
plt.legend(title='Metric', frameon=True, loc='upper right')

for p in ax.patches:
    height = p.get_height()
    if height > 0:
        ax.annotate(f'{height:.3f}', 
                    (p.get_x() + p.get_width() / 2., height),
                    ha='center', va='bottom', 
                    fontsize=9, rotation=0, xytext=(0, 3), 
                    textcoords='offset points')

plt.tight_layout()
fig6_path = fig_dir / "figure6_model_benchmark_comparison.png"
plt.savefig(fig6_path, dpi=300)
plt.close()
print(f"    Saved: {fig6_path}")

# -------------------------------------------------------------
# GRAPH 7: Severe Class Imbalance & SMOTE Resampling Distribution
# -------------------------------------------------------------
print("\n[+] Generating Figure 7: STATS19 Class Distribution & Resampling...")

data_dist = pd.DataFrame({
    'Stage': ['Original STATS19 Training Set', 'Original STATS19 Training Set', 
              'Post Borderline-SMOTE', 'Post Borderline-SMOTE'],
    'Severity Class': ['Slight (Majority: Class 0)', 'Fatal/Serious (Minority: Class 1)', 
                       'Slight (Majority: Class 0)', 'Fatal/Serious (Minority: Class 1)'],
    'Incident Count': [59904, 21314, 59904, 29952]
})

plt.figure(figsize=(9, 6))
ax2 = sns.barplot(
    data=data_dist, 
    x='Stage', 
    y='Incident Count', 
    hue='Severity Class', 
    palette=['#4a90e2', '#d9534f']
)

plt.title('Severity Class Balancing via Borderline-SMOTE', fontsize=14, weight='bold', pad=15)
plt.xlabel('Data Pipeline Stage', fontsize=12, labelpad=10)
plt.ylabel('Total Incidents', fontsize=12, labelpad=10)
plt.ylim(0, 70000)
plt.legend(title='Collision Severity', frameon=True, loc='upper right')

for p in ax2.patches:
    height = p.get_height()
    if height > 0:
        ax2.annotate(f'{int(height):,}', 
                     (p.get_x() + p.get_width() / 2., height),
                     ha='center', va='bottom', 
                     fontsize=10, weight='bold', xytext=(0, 4), 
                     textcoords='offset points')

plt.tight_layout()
fig7_path = fig_dir / "figure7_class_imbalance_distribution.png"
plt.savefig(fig7_path, dpi=300)
plt.close()
print(f"    Saved: {fig7_path}")

print("\n" + "=" * 70)
print("[✓] All 7 Thesis Figures now complete and saved in 'reports/figures/'!")
print("=" * 70)