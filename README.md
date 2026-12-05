# UK Road Safety Risk Engine

**Explainable collision-severity classification and historical road-safety analytics using UK Department for Transport STATS19 data.**

![Python](https://img.shields.io/badge/Python-3.14%20(local%20test)-3776AB?logo=python&logoColor=white) ![Flask](https://img.shields.io/badge/Flask-REST%20API-222222?logo=flask) ![ML](https://img.shields.io/badge/ML-CatBoost%20%7C%20LightGBM%20%7C%20XGBoost-blueviolet) ![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)

> **Research scope:** This system estimates whether a **recorded collision** is classified as *Slight* or *Fatal/Serious*. It does **not** predict whether a collision will occur, establish causation, or provide validated real-time road safety advice.

## Contents

- [Overview](#overview)
- [Dataset and experimental design](#dataset-and-experimental-design)
- [Results](#results)
- [Dashboard](#dashboard)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Run the dashboard](#run-the-dashboard)
- [Testing](#testing)
- [Reproducing research outputs](#reproducing-research-outputs)
- [API endpoints](#api-endpoints)
- [Limitations](#limitations)
- [Academic artefact and handover](#academic-artefact-and-handover)

## Overview

The project combines a reproducible ML workflow, a Flask REST API, a Leaflet-based geospatial map, and an interactive Tailwind CSS dashboard. The **V2 implementation** is the primary application. Original V1 scripts, models and results remain in the repository as legacy research artefacts; V1 metrics should not be mixed with V2 evaluation results.

Key technologies: pandas, scikit-learn, CatBoost, LightGBM, XGBoost, PyTorch TabNet, imbalanced-learn, TreeSHAP, Parquet, Flask, Leaflet and Tailwind CSS. The original project also includes SQLite (`data/road_safety.db`); the V2 API reads its operational analytics from Parquet and saved model artefacts.

## Dataset and experimental design

The processed **2025 STATS19 collision cohort** contains **101,523 records**, after excluding two raw collision records with missing coordinates (raw input: 101,525 records).

| Severity class | Records | Share |
| --- | ---: | ---: |
| Slight (class 0) | 74,880 | 73.76% |
| Fatal or Serious (class 1) | 26,643 | 26.24% |
| **Total** | **101,523** | **100%** |

V2 preserves collision identifiers for integrity checks, but excludes identifiers and target columns from model inputs. It uses **22 configured model features** and a reproducible stratified **60/20/20 train/validation/test** split (`random_state=42`):

| Split | Records | Purpose |
| --- | ---: | --- |
| Train | 60,913 | Fit preprocessing and models |
| Validation | 20,305 | Model comparison, early stopping and threshold selection |
| Test | 20,305 | Final held-out assessment |

Training-only numeric imputation and categorical handling are applied before inference. Seven training configurations were evaluated across five model families: CatBoost (cost-sensitive, unweighted, SMOTENC), LightGBM, XGBoost, TabNet and Logistic Regression.

**Imbalance-method distinction:** V2 evaluates **SMOTENC** on training data only (minority records: 15,985 → 22,464; majority: 44,928). SMOTENC is **not Borderline-SMOTE**. The earlier V1 project describes a Borderline-SMOTE experiment; it should not be presented as a V2 experiment or assumed to have trained the V2 champion. Any divergence from the original proposal must be discussed in the dissertation.

## Results

### Selected V2 model — held-out test

The operational candidate is **cost-sensitive CatBoost**, with decision threshold **0.55** selected using validation Macro F1. These are **test** results, not validation scores.

| Metric | Held-out test result |
| --- | ---: |
| Test observations | 20,305 |
| Average Precision (AP) | **0.4536** |
| ROC-AUC | **0.6912** |
| Macro F1 | **0.6255** |
| Matthews correlation coefficient | 0.2526 |
| Fatal/Serious precision | 43.49% |
| Fatal/Serious recall | 48.62% |
| Classification threshold | 0.55 |

Confusion matrix (rows: actual; columns: predicted):

| | Predicted Slight | Predicted Fatal/Serious |
| --- | ---: | ---: |
| **Actual Slight** | 11,609 | 3,367 |
| **Actual Fatal/Serious** | 2,738 | 2,591 |

The model missed **2,738 of 5,329** high-severity test collisions. Its discrimination is moderate, and it is **not suitable for safety-critical deployment without further validation**. The threshold trades recall for precision and Macro F1; it is not claimed to be the safest operating point.

### Validation model comparison

| Configuration | Validation AP | Validation ROC-AUC | Validation Macro F1 |
| --- | ---: | ---: | ---: |
| CatBoost Unweighted | 0.4574 | 0.6905 | 0.5376 |
| **CatBoost Cost-Sensitive (selected)** | **0.4558** | **0.6915** | **0.6141** |
| CatBoost SMOTENC | 0.4539 | 0.6889 | 0.5438 |
| LightGBM | 0.4534 | 0.6878 | 0.6102 |
| XGBoost | 0.4514 | 0.6866 | 0.6129 |
| TabNet | 0.4250 | 0.6678 | 0.5072 |
| Logistic Regression | 0.4183 | 0.6619 | 0.5821 |

AP is computed with `sklearn.metrics.average_precision_score`; it must not be silently equated with a trapezoidally integrated PR-AUC from an earlier experiment. The selected CatBoost was chosen for operational balance and validation Macro F1 rather than for the highest AP.

Research figures (test confusion matrix, PR/ROC curves, training-sample TreeSHAP, validation comparisons and SMOTENC distribution) are retained in [`reports/figures/v2/`](reports/figures/v2/), rather than cluttering the operational dashboard.

## Dashboard

The V2 dashboard has four modules:

1. **Executive Overview** — historical severity shares by speed limit, lighting, road surface and hour; data loaded from `/api/analytics`.
2. **Geospatial Heatmap** — a reproducible sample of 1,200 historical Fatal/Serious collision coordinates; **not** a prospective hazard prediction or exposure-adjusted map.
3. **Scenario Risk Simulator** — CatBoost severity inference with five local TreeSHAP contributions. The interface uses fixed demonstration defaults for some unexposed features (including location, junction and weekday).
4. **Road Safety Insights** — interactive historical filters, selected-cohort counts, severity shares, comparisons and automatically derived observations.

The simulator reports model-estimated scores; **probability calibration has not been independently established**. SHAP contributions are on the model raw-score/log-odds scale, not causal effects or percentage-point risk changes.

## Repository layout

```text
app/
  api.py                 # Legacy V1 Flask entry point
  api_v2.py              # Primary V2 Flask entry point
  analytics.py           # Historical aggregations
  insights.py            # Filtered insights blueprint
  static/index.html      # V2 dashboard
src/
  preprocess_v2.py       # Dataset construction
  feature_config.py      # 22 feature definitions
  create_splits.py       # Stratified train/validation/test
  train_baseline_v2.py   # Cost-sensitive CatBoost
  train_comparison_v2.py # Logistic Regression, XGBoost, LightGBM
  train_tabnet_v2.py     # TabNet experiment
  train_imbalance_v2.py  # Unweighted and SMOTENC CatBoost
  select_champion_v2.py  # Validation threshold selection
  final_evaluation_v2.py # Held-out test evaluation
  explainability_v2.py   # TreeSHAP research outputs
  generate_supplementary_v2.py
  ...                    # Legacy V1 scripts
models/v2/               # Model bundles, leaderboard, metrics, threshold
reports/figures/v2/      # Research figures and test report
data/processed_collision_dataset_v2.parquet
data/splits_v2/           # Reproducible saved splits
tests/test_api_v2.py     # API smoke tests
requirements.txt
requirements-dev.txt
README.md
```

## Installation

Clone the repository (or extract the clean project ZIP) and open a terminal in its **root directory**. A fresh installation on Windows has **not yet been independently verified**; dependency wheel availability may vary by Python version and platform. The successful development environment was EndeavourOS with Python **3.14.10**. If an install fails, record the Python version and full pip error rather than bypassing dependency constraints.

### Linux / EndeavourOS

```bash
git clone https://github.com/psychic-cyber/uk-road-safety-risk-engine.git
cd uk-road-safety-risk-engine
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Arch-based systems, use a virtual environment rather than installing into the externally managed system Python.

### Windows PowerShell

```powershell
git clone https://github.com/psychic-cyber/uk-road-safety-risk-engine.git
cd uk-road-safety-risk-engine
py -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell activation is restricted, use `venv\Scripts\python.exe` directly for subsequent commands instead of changing machine-wide execution policy. If using a ZIP, skip `git clone` and navigate to the extracted project root.

> **Branch note:** At the time of writing, V2 changes were committed locally on `dev/project-improvements` (`354269e`). The public `main` branch may still contain V1 until V2 is pushed and merged. For a fresh clone, switch to the published V2 branch once available, or use the final release branch identified by the maintainer. Do not assume the public GitHub URL already serves V2.

## Run the dashboard

With the virtual environment active, from the repository root:

```bash
python -m app.api_v2
```

Open **http://127.0.0.1:5001** in your browser. The dashboard loads saved `models/v2/` artefacts and `data/processed_collision_dataset_v2.parquet`; **model retraining is not needed to start it**. The server uses Flask's development server for local research demonstration, not production hosting.

Legacy V1: `python -m app.api` (separate, older implementation; not the V2 entry point).

## Testing

Install development dependencies and run the smoke tests:

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest tests/ -v
```

**Observed local result:** six tests passed with Python 3.14.10 and pytest 9.2.0. These cover basic stats, analytics, insights response, map points, a prediction and invalid hour handling. They do **not** establish comprehensive input validation, frontend behaviour, Windows portability, model calibration or deployment security.

## Reproducing research outputs

The repository includes saved V2 datasets, model artefacts, validation metrics and test figures. From the project root, the research workflow is:

```bash
python -m src.preprocess_v2
python -m src.create_splits
python -m src.train_baseline_v2
python -m src.train_comparison_v2
python -m src.train_tabnet_v2
python -m src.train_imbalance_v2
python -m src.select_champion_v2
python -m src.final_evaluation_v2
python -m src.explainability_v2
python -m src.generate_supplementary_v2
```

**Caution:** This is the documented experimental sequence, not a claim that rerunning it has been verified end-to-end on a clean machine. The consolidated leaderboard `models/v2/full_validation_leaderboard.csv` was created from individual experiment outputs; the consolidation step is not yet packaged as a standalone script. If retraining, regenerate that leaderboard before relying on the API's `/api/stats` response. Retraining or overwriting saved models may change results; retain the committed artefacts as the submitted evaluation snapshot.

## API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/` | Dashboard |
| GET | `/api/stats` | Dataset totals, V2 test metrics, validation leaderboard |
| GET | `/api/analytics` | Historical condition/hour aggregates |
| GET | `/api/insights` | Filtered historical insights (query parameters handled by blueprint) |
| GET | `/api/map-points` | Sampled historical high-severity coordinates |
| POST | `/api/predict` | Collision-conditional severity score and local SHAP |
| GET | `/figures/<filename>` | V2 research figure assets |

For example:

```bash
curl http://127.0.0.1:5001/api/stats
```

## Limitations

- **Prediction timing:** `number_of_casualties`, `has_pedestrian` and other incident-derived inputs may only be known after a collision. The system is a collision-conditional severity classifier, not a pre-collision forecasting service.
- **No exposure denominator:** Historical severity percentages describe *recorded collisions*, not risk per vehicle-mile, journey or road user.
- **No causal inference:** Feature importance, SHAP and subgroup comparisons describe associations or model behaviour, not the effect of interventions.
- **Moderate discrimination and missed cases:** Test ROC-AUC ≈ 0.69; high-risk recall ≈ 48.62% at threshold 0.55.
- **Calibration and generalization:** Probability calibration, independent temporal/spatial validation and external deployment evaluation remain future work.
- **Categorical semantics:** STATS19 missing/unknown/not-applicable codes and their interpretation should be cross-checked against the official codebook; no-junction patterns are not sufficient proof of a particular sentinel meaning.
- **Resampling:** SMOTENC is not Borderline-SMOTE, and synthetic examples do not represent new observed collisions.
- **Portability:** Local Linux smoke tests passed; a fresh Windows install and end-to-end reproduction still require verification.

## Academic artefact and handover

This computing artefact supports an **MSc Information Technology (Data Analytics)** project at the **University of the West of Scotland (London Campus)**. The final dissertation should cite the **actual public repository owned or submitted by the student**, describe the V2 experimental design and its limitations, and ensure examiners can access the repository and installation/evaluation instructions.

For handover, exclude `venv/`, `.git/` (if the recipient will initialize their own repository), caches and local backups. Preserve source code, required data/model artefacts, tests, figures, requirements and this README. Verify the dashboard and tests on the recipient's Windows machine before claiming Windows support.

---

**Research prototype only.** Not for safety-critical operational decisions.
