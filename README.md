# UK Road Safety Risk Engine — Explainable AI & Geospatial Collision Severity Modelling

An end-to-end machine learning, resampling, and Explainable AI (TreeSHAP) framework for UK Department for Transport (STATS19) road collision severity prediction, paired with a Flask REST API and interactive web dashboard.

## Overview & Key Results

- **Dataset:** 101,523 processed collision records (74,880 Slight / Class 0 and 26,643 Fatal or Serious / Class 1) with an 80:20 stratified train/test split (81,218 train / 20,305 test).
- **Imbalance Handling:** Borderline-SMOTE applied to the training set (increasing minority training cases from 21,314 to 29,952) alongside cost-sensitive weighting.
- **Champion Model (CatBoost):** Achieves **0.4515 PR-AUC**, **0.6890 ROC-AUC**, **0.6117 Macro F1**, and **60.57% high-risk recall** on the held-out test set, outperforming LightGBM (0.4512 PR-AUC), XGBoost (0.4502 PR-AUC), PyTorch TabNet (0.4297 PR-AUC), and L2-regularized Logistic Regression (0.4169 PR-AUC).
- **Explainability & Storage:** Global and local risk attributions via TreeSHAP, with processed artifacts and records stored across Parquet files and SQLite (`road_safety.db`).
- **Interactive Dashboard:** Decoupled Flask backend (`app/api.py`) serving Executive Telemetry, Geospatial Heatmap, Scenario Risk Simulator, and Explainable AI & Diagnostics views.

## Repository Structure

- `app/` — Flask API (`app/api.py`) and frontend static assets
- `src/` — Data pipeline, preprocessing, resampling, model training/evaluation, and TreeSHAP scripts
- `models/` — Saved trained models and evaluation artifacts
- `data/` — Processed datasets, Parquet files, and SQLite database
- `notebooks/` — Exploratory analysis and experimentation notebooks
- `reports/` — Generated benchmark charts and evaluation figures
- `catboost_info/` — CatBoost training logs and metrics

## Setup & Installation

### Linux (EndeavourOS / Arch & General Linux)

1. Open a terminal inside the project directory:
   ```bash
   cd uk-road-safety
   ```

2. Create and activate a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   python -m pip install --upgrade pip
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Windows (PowerShell / Command Prompt)

1. Open PowerShell or Command Prompt inside the project directory:
   ```powershell
   cd uk-road-safety
   ```

2. Create and activate a virtual environment:
   ```powershell
   python -m venv venv
   venv\Scripts\activate
   python -m pip install --upgrade pip
   ```

3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

## Running the Application

### Linux

1. With `venv` active inside `uk-road-safety`, start the Flask server:
   ```bash
   python3 app/api.py
   ```

2. Open `http://127.0.0.1:5000` (or the URL printed in the terminal) in your browser to view the dashboard.

### Windows

1. With `venv` active inside `uk-road-safety`, start the Flask server:
   ```powershell
   python app\api.py
   ```

2. Open `http://127.0.0.1:5000` (or the URL printed in the terminal) in your browser to view the dashboard.

## Academic Artefact Note

This repository contains the computing artefact accompanying the MSc Information Technology (Data Analytics) project at the University of the West of Scotland (London Campus). Ensure repository visibility/access is configured for markers and link this repository in the final dissertation submission.