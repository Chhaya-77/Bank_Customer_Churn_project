"""
Model evaluation module for Bank Customer Churn prediction.
Computes comprehensive classification metrics, confusion matrices,
ROC curves, precision-recall curves, and calibration metrics.
"""

import sys
from pathlib import Path
from typing import Dict, Any, Tuple

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
)


def evaluate_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """
    Evaluates a trained classifier on test data.
    Computes threshold-dependent and threshold-independent metrics.
    """
    # Probability predictions
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        d = model.decision_function(X_test)
        y_proba = 1 / (1 + np.exp(-d))
    else:
        y_proba = model.predict(X_test).astype(float)

    # Predictions based on chosen threshold
    y_pred = (y_proba >= threshold).astype(int)

    # Core Metrics
    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)
    brier = brier_score_loss(y_test, y_proba)

    # Confusion Matrix: tn, fp, fn, tp
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    # ROC and PR curves
    fpr, tpr, roc_thresh = roc_curve(y_test, y_proba)
    precision_vals, recall_vals, pr_thresh = precision_recall_curve(y_test, y_proba)

    # Optimal threshold based on maximum F1 score
    f1_scores = 2 * (precision_vals * recall_vals) / (precision_vals + recall_vals + 1e-10)
    best_idx = np.argmax(f1_scores)
    optimal_thresh = float(pr_thresh[best_idx]) if best_idx < len(pr_thresh) else 0.50
    best_f1 = float(f1_scores[best_idx])

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "confusion_matrix": cm.tolist(),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "optimal_threshold": optimal_thresh,
        "optimal_f1": best_f1,
        "probabilities": y_proba,
        "predictions": y_pred,
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr_curve": {"precision": precision_vals.tolist(), "recall": recall_vals.tolist()},
    }


def compare_models(results_dict: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """
    Creates a clean comparative leaderboard DataFrame from multiple model results.
    """
    records = []
    for name, res in results_dict.items():
        records.append({
            "Model": name,
            "Accuracy": res["accuracy"],
            "Balanced Acc": res["balanced_accuracy"],
            "Precision": res["precision"],
            "Recall": res["recall"],
            "F1-Score": res["f1_score"],
            "ROC-AUC": res["roc_auc"],
            "PR-AUC": res["pr_auc"],
            "Brier Score": res["brier_score"],
            "Optimal Thresh": res["optimal_threshold"],
            "Max F1": res["optimal_f1"],
        })
    df_compare = pd.DataFrame(records).sort_values(by="ROC-AUC", ascending=False).reset_index(drop=True)
    return df_compare
