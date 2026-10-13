"""
Model training, hyperparameter configuration, and cross-validation module.
Implements Logistic Regression benchmark, Decision Tree, Random Forest,
Gradient Boosting, XGBoost, and LightGBM models.
"""

import sys
from pathlib import Path
from typing import Dict, Any, Tuple

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import joblib
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.config import (
    CATEGORICAL_COLS,
    NUMERICAL_COLS,
    ENGINEERED_COLS,
    MODELS_DIR,
    RANDOM_STATE,
    CV_FOLDS,
)
from src.data_loader import get_train_test_data
from src.evaluate import evaluate_model, compare_models


def build_preprocessor() -> Tuple[ColumnTransformer, list]:
    """
    Builds standard ColumnTransformer for categorical one-hot encoding
    and numerical feature standard scaling.
    """
    num_features = NUMERICAL_COLS + ENGINEERED_COLS
    cat_features = CATEGORICAL_COLS

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                num_features,
            ),
            (
                "cat",
                OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"),
                cat_features,
            ),
        ],
        remainder="drop",
    )
    return preprocessor, num_features, cat_features


def get_model_candidates(scale_pos_weight: float = 1.0) -> Dict[str, Any]:
    """
    Returns candidate models with calibrated hyper-parameters.
    Includes baseline logistic regression, decision tree, random forest,
    gradient boosting, XGBoost, and LightGBM.
    """
    return {
        "Logistic Regression (Baseline)": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            solver="lbfgs",
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_split=20,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_split=10,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.08,
            max_depth=4,
            subsample=0.85,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            learning_rate=0.06,
            max_depth=4,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            verbosity=-1,
            n_jobs=-1,
        ),
    }


def train_and_evaluate_all(
    save_artifacts: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any], Any]:
    """
    Orchestrates full training, cross-validation, test evaluation, and model selection.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data and performing stratified train-test split...")
    X_train, X_test, y_train, y_test = get_train_test_data()

    # Calculate class imbalance ratio for positive class weight
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    imbalance_ratio = neg_count / pos_count
    print(f"Dataset split: Train={len(X_train)} samples, Test={len(X_test)} samples")
    print(f"Class imbalance: Retained={neg_count}, Churned={pos_count} (Ratio: {imbalance_ratio:.2f})")

    preprocessor, num_features, cat_features = build_preprocessor()
    candidates = get_model_candidates(scale_pos_weight=imbalance_ratio)

    results = {}
    fitted_pipelines = {}
    cv_scores = {}

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    print("\nStarting Model Cross-Validation and Evaluation:")
    print("-" * 65)

    for name, clf in candidates.items():
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", clf),
        ])

        # 5-fold Cross-Validation on ROC-AUC
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        cv_scores[name] = {
            "cv_roc_auc_mean": float(cv_auc.mean()),
            "cv_roc_auc_std": float(cv_auc.std()),
        }

        # Fit on full training set
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        # Evaluate on hold-out test set
        eval_metrics = evaluate_model(pipe, X_test, y_test, threshold=0.50)
        results[name] = eval_metrics

        print(
            f"[{name}] "
            f"CV ROC-AUC: {cv_auc.mean():.4f} (+/- {cv_auc.std():.4f}) | "
            f"Test ROC-AUC: {eval_metrics['roc_auc']:.4f} | "
            f"Test PR-AUC: {eval_metrics['pr_auc']:.4f} | "
            f"Test F1: {eval_metrics['f1_score']:.4f}"
        )

    # Comparison Leaderboard
    leaderboard = compare_models(results)
    # Add CV scores
    leaderboard["CV ROC-AUC Mean"] = leaderboard["Model"].map(lambda m: cv_scores[m]["cv_roc_auc_mean"])
    leaderboard["CV ROC-AUC Std"] = leaderboard["Model"].map(lambda m: cv_scores[m]["cv_roc_auc_std"])

    # Reorder columns
    display_cols = [
        "Model",
        "CV ROC-AUC Mean",
        "ROC-AUC",
        "PR-AUC",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "Brier Score",
        "Optimal Thresh",
        "Max F1",
    ]
    leaderboard = leaderboard[display_cols]

    print("\n" + "=" * 80)
    print("MODEL COMPARATIVE LEADERBOARD:")
    print("=" * 80)
    print(leaderboard.to_string(index=False))

    # Select Best Model based on ROC-AUC
    best_model_name = leaderboard.iloc[0]["Model"]
    best_pipeline = fitted_pipelines[best_model_name]
    print(f"\n>>> Selected Best Champion Model: {best_model_name}")

    if save_artifacts:
        # Save champion pipeline
        best_model_path = MODELS_DIR / "best_model.joblib"
        joblib.dump(best_pipeline, best_model_path)

        # Save all pipelines
        joblib.dump(fitted_pipelines, MODELS_DIR / "all_pipelines.joblib")

        # Save feature names after transformation
        fitted_preprocessor = best_pipeline.named_steps["preprocessor"]
        cat_encoder = fitted_preprocessor.named_transformers_["cat"]
        encoded_cat_cols = cat_encoder.get_feature_names_out(cat_features).tolist()
        all_transformed_feature_names = num_features + encoded_cat_cols

        feature_metadata = {
            "numerical_features": num_features,
            "categorical_features": cat_features,
            "transformed_feature_names": all_transformed_feature_names,
            "champion_model_name": best_model_name,
            "optimal_threshold": float(results[best_model_name]["optimal_threshold"]),
            "optimal_f1": float(results[best_model_name]["optimal_f1"]),
        }
        with open(MODELS_DIR / "feature_metadata.json", "w") as f:
            json.dump(feature_metadata, f, indent=2)

        # Save leaderboard
        leaderboard.to_csv(MODELS_DIR / "model_leaderboard.csv", index=False)

        # Save test evaluation metrics
        clean_results = {}
        for k, v in results.items():
            clean_results[k] = {
                m: v[m] for m in [
                    "accuracy", "balanced_accuracy", "precision", "recall",
                    "f1_score", "roc_auc", "pr_auc", "brier_score",
                    "optimal_threshold", "optimal_f1",
                    "true_negatives", "false_positives", "false_negatives", "true_positives",
                    "roc_curve", "pr_curve",
                ]
            }
        with open(MODELS_DIR / "evaluation_results.json", "w") as f:
            json.dump(clean_results, f, indent=2)

        # Save test dataset and predictions for interactive dashboard
        test_df_export = X_test.copy()
        test_df_export["Exited_Actual"] = y_test.values
        for model_name, pipe in fitted_pipelines.items():
            clean_col_name = "Proba_" + model_name.split()[0].replace("(", "").replace(")", "")
            test_df_export[clean_col_name] = pipe.predict_proba(X_test)[:, 1]

        test_df_export.to_csv(MODELS_DIR / "test_evaluation_data.csv", index=False)
        print(f"\nArtifacts successfully saved to {MODELS_DIR.resolve()}")

    return leaderboard, results, best_pipeline


if __name__ == "__main__":
    train_and_evaluate_all()
