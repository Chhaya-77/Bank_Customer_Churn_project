# 🏦 Predictive Modeling and Risk Scoring for Bank Customer Churn

[![Python Version](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit%201.30%2B-FF4B4B.svg)](https://streamlit.io/)
[![Supervisory Framework](https://img.shields.io/badge/Supervisory-ECB%20TRIM%20%7C%20EU%20AI%20Act-1E3A8A.svg)](https://www.ecb.europa.eu/)

An institutional-grade predictive machine learning and risk scoring intelligence system for European retail banks. Developed to transition banking retention from reactive post-exit recovery to proactive, explainable, and precision-targeted client preservation.

---

## 📌 Executive Overview

Customer churn directly impairs **Customer Lifetime Value (CLV)**, destabilizes core deposit liquidity, and reduces cross-sell potential. While traditional analytics identify churn after accounts are closed, this project introduces a predictive early warning system that assigns quantitative churn probability scores (0.0 to 1.0) and assigns accounts into four actionable risk tiers.

### 🌟 Key Results
- **Dataset:** 10,000 verified European retail banking customers across **France, Germany, and Spain**.
- **Champion Architecture:** **LightGBM Gradient Boost** achieving:
  - **ROC-AUC:** `0.8646` (vs 0.8401 baseline Logistic Regression)
  - **PR-AUC:** `0.7103` (Precision-Recall under class imbalance)
  - **Accuracy:** `86.55%` (at calibrated decision threshold)
  - **Calibration:** Brier Score of `0.1348`
- **Domain Engineering:** Engineered ratios (`BalanceSalaryRatio`, `ProductDensity`, `AgeInactiveInteraction`, `AgeTenureRatio`) account for 4 of the top 10 global predictive drivers.
- **Explainability:** Compliance-grade local and global **TreeSHAP** attribution meeting **European Central Bank (ECB)** and **GDPR Article 22** requirements.
- **Interactive Application:** Full-featured Streamlit web application with 7 modules, including real-time risk calculation, what-if intervention simulation, and batch portfolio scoring.

---

## 🏛️ Repository Architecture

```
Bank Customer Churn/
├── European_Bank.csv                 # Raw dataset (10,000 records)
├── requirements.txt                  # Python package dependencies
├── README.md                         # Comprehensive project documentation
├── RESEARCH_PAPER.md                 # Full academic & industry research paper
├── EXECUTIVE_SUMMARY_STAKEHOLDERS.md # ECB & supervisory executive briefing
├── app.py                            # Streamlit multi-module web application
│
├── src/                              # Modular source codebase
│   ├── __init__.py
│   ├── config.py                     # Configuration, thresholds, and retention mappings
│   ├── data_loader.py                # Schema validation & stratified splitting
│   ├── feature_engineering.py        # Domain ratios, interactions, and indicators
│   ├── model_training.py             # Model training pipelines & cross-validation
│   ├── evaluate.py                   # Metrics, ROC/PR curves, and threshold analysis
│   ├── explainability.py             # SHAP explainer & publication figure generator
│   └── utils.py                      # Formatting and helper utilities
│
├── models/                           # Serialized models and artifacts
│   ├── best_model.joblib             # Champion LightGBM trained pipeline
│   ├── all_pipelines.joblib          # All 6 trained model pipelines
│   ├── feature_metadata.json         # Transformed feature columns and metadata
│   ├── model_leaderboard.csv         # Comparative benchmark table
│   ├── evaluation_results.json       # Thresholds, confusion matrices, and curves
│   ├── shap_global_importance.csv    # Mean absolute SHAP values per feature
│   └── test_evaluation_data.csv      # Precomputed holdout test cohort
│
├── figures/                          # Saved publication-quality visualizations
│   ├── roc_curves_comparison.png     # ROC curves for all 6 models
│   ├── pr_curves_comparison.png      # Precision-Recall curves
│   ├── confusion_matrix.png          # Champion model confusion matrix
│   ├── shap_beeswarm.png             # SHAP beeswarm summary plot
│   ├── shap_feature_importance.png   # Global SHAP feature ranking
│   ├── churn_probability_density.png # Probability density by actual churn status
│   ├── eda_geography_gender_churn.png# Geographical and gender churn rates
│   ├── eda_products_activity_churn.png# Product count and active status churn
│   ├── eda_age_distribution.png      # Age density curves
│   └── eda_correlation_matrix.png    # Correlation heatmap of features
│
├── scripts/                          # Execution scripts
│   ├── run_eda.py                    # Generates all EDA figures
│   └── train_all_models.py           # Master script: EDA + training + figures
│
└── tests/                            # Automated test suite
    └── test_pipeline.py              # Pytest unit & integration tests
```

---

## 🚀 Quickstart & Setup Guide

### 1. Environment Setup
Clone or navigate to the repository and activate a Python 3.12+ environment:

```bash
# Windows PowerShell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the Interactive Streamlit Web Application
```bash
streamlit run app.py
```
The application will launch automatically in your browser at `http://localhost:8501`.

### 4. Run Automated Test Suite
```bash
pytest tests/test_pipeline.py -v
```

### 5. Re-Train All Models & Re-Generate Figures (Optional)
To retrain all models from scratch and recreate all figures:
```bash
python scripts/train_all_models.py
```

---

## 🔬 Model Benchmark Leaderboard

Models evaluated via **Stratified 5-Fold Cross-Validation** on 8,000 training records and tested on a 2,000-instance holdout test set (churn rate: 20.37%):

| Model Architecture | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test Accuracy | Precision | Recall | F1-Score | Brier Score | Optimal Cutoff |
|---|---|---|---|---|---|---|---|---|---|
| **LightGBM (Champion)** | **0.8587** | **0.8646** | **0.7103** | 80.65% | 51.73% | **73.46%** | **0.6071** | 0.1349 | **0.603** |
| **XGBoost** | **0.8631** | 0.8645 | **0.7151** | 80.80% | 52.01% | 73.22% | 0.6082 | 0.1356 | 0.640 |
| **Random Forest** | 0.8557 | 0.8612 | 0.6967 | 82.35% | 55.27% | 69.53% | 0.6159 | 0.1309 | 0.610 |
| **Gradient Boosting** | 0.8580 | 0.8594 | 0.7068 | **86.55%** | **77.17%** | 48.16% | 0.5930 | **0.1014** | 0.343 |
| **Decision Tree** | 0.8366 | 0.8416 | 0.6554 | 75.35% | 43.94% | 76.66% | 0.5586 | 0.1532 | 0.626 |
| **Logistic Regression (Base)**| 0.8386 | 0.8401 | 0.6643 | 77.25% | 46.24% | 72.48% | 0.5646 | 0.1564 | 0.646 |

---

## 🔍 Core Behavioral Insights & Discoveries

1. **The Multi-Product Paradox:**
   - 1 Product: 27.7% churn
   - **2 Products:** **7.58% churn (Optimal sweet spot)**
   - 3 Products: **82.7% churn**
   - 4 Products: **100.0% churn**
   *Takeaway:* Bundling without digital unification causes severe customer friction.

2. **The German Market Disparity:**
   - Germany: **32.44% churn** (with 100% positive average balance of €119,730)
   - France: **16.15% churn**
   - Spain: **16.67% churn**
   *Takeaway:* Affluent German depositors exhibit high rate-sensitivity and cross-border yield mobility.

3. **Age Vulnerability:**
   - Peaks sharply between ages 51 and 60 (56.2% churn rate), threatening prime wealth-generating accounts.

4. **Domain Engineering Validation:**
   - Newly created features (`AgeInactiveInteraction`, `BalanceSalaryRatio`, `CreditScoreAgeRatio`, and `AgeTenureRatio`) rank directly in the top 10 global drivers of model predictions.

---

## 🖥️ Streamlit Web Application Modules

The application is structured into 7 core modules:

1. **🎯 Churn Risk Calculator & Diagnosis:** Single-customer interactive profiling, real-time probability gauge, risk classification tier, and local SHAP waterfall attribution.
2. **🔮 What-If Scenario Simulator:** Real-time sensitivity sandbox comparing a baseline customer profile against simulated retention interventions (e.g. digital activation, bundle rationalization).
3. **📊 Population & Cohort Risk:** Interactive histograms and pie charts segmented by country, gender, and product portfolio with customizable cut-off thresholds.
4. **🧠 Explainability & SHAP Dashboard:** Global feature rankings, SHAP beeswarm visualizations, and regulatory compliance interpretations.
5. **📂 Portfolio Batch Scoring:** Scored portfolio ledger displaying aggregated liquid balance at risk, filterable by risk tier with one-click CSV export.
6. **🏆 Model Leaderboard:** Interactive metrics comparison across all 6 models with high-resolution ROC and Precision-Recall curves.
7. **⚖️ Governance & Compliance:** European Central Bank (ECB) supervisory checklist, algorithmic fairness analysis, and disparate impact metrics.

---

## 📋 Institutional Risk Scoring Taxonomy

```
┌───────────────┬────────────────────┬──────────────────┬────────────────────────────────────────────────────────┐
│ Risk Tier     │ Probability Band   │ Priority Level   │ Recommended Action Playbook                            │
├───────────────┼────────────────────┼──────────────────┼────────────────────────────────────────────────────────┤
│ **Low**       │ [0.00, 0.20)       │ Standard         │ Maintain standard service; periodic non-intrusive care.│
│ **Moderate**  │ [0.20, 0.45)       │ Medium           │ In-app digital nudges; encourage second core product.  │
│ **High**      │ [0.45, 0.70)       │ High (48h SLA)   │ Dedicated Relationship Manager outreach; fee waivers.  │
│ **Critical**  │ [0.70, 1.00]       │ Urgent (24h SLA) │ Executive outreach; unbundle complex 3+ product setup. │
└───────────────┴────────────────────┴──────────────────┴────────────────────────────────────────────────────────┘
```

---

## 📄 Key Deliverables

- 📘 [Research Paper](RESEARCH_PAPER.md): Comprehensive academic & industry analysis of methodology, EDA, feature engineering, and model benchmarks.
- 📑 [Executive Summary for Stakeholders](EXECUTIVE_SUMMARY_STAKEHOLDERS.md): High-level executive briefing tailored for ECB banking supervision and bank leadership.
- 💻 [Streamlit Application](app.py): Complete web interface for interactive risk scoring and simulation.

---

## ⚖️ Supervisory Compliance & Ethics

- **GDPR Article 22 ("Right to an Explanation"):** Satisfied through local TreeSHAP attribution for every customer evaluation.
- **European Central Bank (ECB) TRIM Guidelines:** Full documentation of data handling, absence of data leakage, stratified validation, and probability calibration.
- **Fairness & Non-Discrimination:** Models are deployed strictly for **proactive customer support, fee relief, and loyalty engagement**, never for adverse service denial or predatory pricing.

---

*Developed for Advanced Quantitative Retail Banking Intelligence & Risk Scoring.*
