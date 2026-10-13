"""
Master training and generation script for Bank Customer Churn system.
Executes data loading, stratified train-test splitting, cross-validation,
model benchmarking, artifact serialization, EDA, and SHAP figure generation.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_training import train_and_evaluate_all
from src.explainability import generate_and_save_visualizations
from scripts.run_eda import run_eda


def main():
    print("=================================================================")
    print("  BANK CUSTOMER CHURN: PREDICTIVE MODELING & RISK SCORING")
    print("=================================================================\n")

    print("[STEP 1/3] Generating Exploratory Data Analysis (EDA) Charts...")
    run_eda()

    print("\n[STEP 2/3] Training and Benchmarking All ML Classifiers...")
    leaderboard, results, best_model = train_and_evaluate_all(save_artifacts=True)

    print("\n[STEP 3/3] Generating SHAP Explainability & Performance Figures...")
    generate_and_save_visualizations()

    print("\n=================================================================")
    print("  PIPELINE EXECUTION COMPLETE! ALL ARTIFACTS AND MODELS SAVED.")
    print("=================================================================")


if __name__ == "__main__":
    main()
