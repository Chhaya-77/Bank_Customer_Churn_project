"""
Model explainability module for Bank Customer Churn prediction.
Provides SHAP values (global and local), partial dependence,
and feature importance rankings for compliance and governance.
"""

import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import joblib
import numpy as np
import pandas as pd
import shap

from src.config import MODELS_DIR, FIGURES_DIR
from src.feature_engineering import add_engineered_features


class ChurnExplainer:
    """
    Encapsulates SHAP and tree-based explainability for the champion model.
    """

    def __init__(self, model_pipeline=None, metadata: dict = None):
        if model_pipeline is None:
            self.pipeline = joblib.load(MODELS_DIR / "best_model.joblib")
        else:
            self.pipeline = model_pipeline

        if metadata is None:
            with open(MODELS_DIR / "feature_metadata.json", "r") as f:
                self.metadata = json.load(f)
        else:
            self.metadata = metadata

        self.preprocessor = self.pipeline.named_steps["preprocessor"]
        self.classifier = self.pipeline.named_steps["classifier"]
        self.feature_names = self.metadata["transformed_feature_names"]

        # Initialize TreeExplainer
        self.explainer = shap.TreeExplainer(self.classifier)

    def explain_global(self, X_sample: pd.DataFrame) -> pd.DataFrame:
        """
        Computes mean absolute SHAP value for each feature over a sample dataset.
        Returns sorted DataFrame.
        """
        X_trans = self.preprocessor.transform(X_sample)
        shap_values = self.explainer.shap_values(X_trans)
        if isinstance(shap_values, list):
            shap_matrix = shap_values[1]  # positive class
        else:
            shap_matrix = shap_values

        mean_abs_shap = np.abs(shap_matrix).mean(axis=0)
        df_importance = pd.DataFrame({
            "Feature": self.feature_names,
            "Mean_Abs_SHAP": mean_abs_shap,
        }).sort_values(by="Mean_Abs_SHAP", ascending=False).reset_index(drop=True)
        return df_importance

    def explain_local(self, single_row_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Computes local feature contribution (SHAP values) for a single customer.
        Returns base value, churn probability, and ordered positive/negative drivers.
        """
        # Ensure engineered features are added if not already present
        if "BalanceSalaryRatio" not in single_row_df.columns:
            single_row_df = add_engineered_features(single_row_df)

        X_trans = self.preprocessor.transform(single_row_df)
        shap_values = self.explainer.shap_values(X_trans)

        if isinstance(shap_values, list):
            sv = shap_values[1][0]
        elif isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 2:
            sv = shap_values[0]
        else:
            sv = shap_values

        # Base value (expected value)
        expected_val = self.explainer.expected_value
        if isinstance(expected_val, (list, np.ndarray)):
            base_val = float(expected_val[-1])
        else:
            base_val = float(expected_val)

        # Churn probability
        prob = float(self.pipeline.predict_proba(single_row_df)[0, 1])

        # Combine features with values and SHAP impact
        raw_vals = X_trans[0]
        contributions = []
        for name, val, shap_val in zip(self.feature_names, raw_vals, sv):
            contributions.append({
                "feature": name,
                "transformed_value": float(val),
                "shap_impact": float(shap_val),
                "direction": "Increases Risk" if shap_val > 0 else "Decreases Risk",
            })

        df_contrib = pd.DataFrame(contributions)
        df_pos = df_contrib[df_contrib["shap_impact"] > 0].sort_values(by="shap_impact", ascending=False)
        df_neg = df_contrib[df_contrib["shap_impact"] < 0].sort_values(by="shap_impact", ascending=True)

        return {
            "churn_probability": prob,
            "base_value": base_val,
            "top_risk_drivers": df_pos.to_dict(orient="records"),
            "top_retention_drivers": df_neg.to_dict(orient="records"),
            "all_contributions": df_contrib.to_dict(orient="records"),
        }


def generate_and_save_visualizations():
    """
    Generates and saves publication-quality figures:
    - ROC Curves
    - PR Curves
    - Confusion Matrix
    - Feature Importances
    - SHAP Beeswarm
    - Partial Dependence Plots
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams["font.sans-serif"] = "Arial"
    plt.rcParams["axes.edgecolor"] = "#cccccc"

    # Load test data and models
    test_df = pd.read_csv(MODELS_DIR / "test_evaluation_data.csv")
    feature_cols = [c for c in test_df.columns if not c.startswith("Exited") and not c.startswith("Proba_")]
    X_test = test_df[feature_cols]
    y_test = test_df["Exited_Actual"]

    all_pipelines = joblib.load(MODELS_DIR / "all_pipelines.joblib")
    with open(MODELS_DIR / "feature_metadata.json") as f:
        meta = json.load(f)

    # 1. ROC Curves Comparison
    plt.figure(figsize=(9, 7))
    for name, pipe in all_pipelines.items():
        y_prob = pipe.predict_proba(X_test)[:, 1]
        from sklearn.metrics import roc_curve, roc_auc_score
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], color="grey", lw=1.5, linestyle="--", label="Random Chance (0.50)")
    plt.title("Model Discrimination: ROC Curves Comparison", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=12)
    plt.ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=12)
    plt.legend(loc="lower right", frameon=True, fontsize=10)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "roc_curves_comparison.png", dpi=300)
    plt.close()

    # 2. Precision-Recall Curves Comparison
    plt.figure(figsize=(9, 7))
    for name, pipe in all_pipelines.items():
        y_prob = pipe.predict_proba(X_test)[:, 1]
        from sklearn.metrics import precision_recall_curve, average_precision_score
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        plt.plot(rec, prec, lw=2, label=f"{name} (PR-AUC = {ap:.3f})")
    plt.title("Precision-Recall Curves (Imbalanced Churn Evaluation)", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Recall (Coverage of Churners)", fontsize=12)
    plt.ylabel("Precision (Accuracy of Churn Alarms)", fontsize=12)
    plt.legend(loc="upper right", frameon=True, fontsize=10)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "pr_curves_comparison.png", dpi=300)
    plt.close()

    # 3. Confusion Matrix for Best Model (LightGBM)
    best_pipe = joblib.load(MODELS_DIR / "best_model.joblib")
    y_pred_best = (best_pipe.predict_proba(X_test)[:, 1] >= 0.50).astype(int)
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, y_pred_best)

    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Retained (0)", "Churned (1)"],
        yticklabels=["Retained (0)", "Churned (1)"],
        cbar=False,
        annot_kws={"size": 14, "weight": "bold"},
    )
    plt.title("Confusion Matrix: Champion Model @ Threshold = 0.50", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Predicted Outcome", fontsize=11, fontweight="bold")
    plt.ylabel("Actual Outcome", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=300)
    plt.close()

    # 4. Global Feature Importance (SHAP Mean Abs)
    explainer = ChurnExplainer(best_pipe, meta)
    df_shap_imp = explainer.explain_global(X_test)
    df_shap_imp.to_csv(MODELS_DIR / "shap_global_importance.csv", index=False)

    plt.figure(figsize=(10, 8))
    top15 = df_shap_imp.head(15).iloc[::-1]
    colors = ["#2563EB" if "Interaction" not in f and "Ratio" not in f else "#7C3AED" for f in top15["Feature"]]
    plt.barh(top15["Feature"], top15["Mean_Abs_SHAP"], color=colors, edgecolor="black", alpha=0.85)
    plt.title("Top Feature Importances (Global Mean |SHAP Value|)", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Mean |SHAP Value| (Impact on Model Log-Odds)", fontsize=12)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_feature_importance.png", dpi=300)
    plt.close()

    # 5. SHAP Summary Beeswarm Plot
    X_trans = explainer.preprocessor.transform(X_test)
    shap_vals = explainer.explainer.shap_values(X_trans)
    if isinstance(shap_vals, list):
        shap_matrix = shap_vals[1]
    else:
        shap_matrix = shap_vals

    plt.figure(figsize=(11, 8))
    shap.summary_plot(
        shap_matrix,
        X_trans,
        feature_names=explainer.feature_names,
        max_display=15,
        show=False,
    )
    plt.title("SHAP Beeswarm Summary Plot: Churn Impact Distribution", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_beeswarm.png", dpi=300)
    plt.close()

    # 6. Churn Probability Distribution by Actual Status
    plt.figure(figsize=(9, 5))
    y_prob_best = best_pipe.predict_proba(X_test)[:, 1]
    sns.kdeplot(y_prob_best[y_test == 0], label="Actual Retained (0)", fill=True, color="#10B981", alpha=0.4, lw=2)
    sns.kdeplot(y_prob_best[y_test == 1], label="Actual Churned (1)", fill=True, color="#EF4444", alpha=0.4, lw=2)
    plt.axvline(0.50, color="black", linestyle="--", lw=1.5, label="Standard Cutoff (0.50)")
    plt.axvline(meta["optimal_threshold"], color="#7C3AED", linestyle=":", lw=2, label=f"Optimal F1 Cutoff ({meta['optimal_threshold']:.2f})")
    plt.title("Predicted Churn Probability Distribution by Customer Retention Status", fontsize=13, fontweight="bold")
    plt.xlabel("Predicted Churn Probability", fontsize=11)
    plt.ylabel("Density", fontsize=11)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "churn_probability_density.png", dpi=300)
    plt.close()

    print(f"Publication-ready figures successfully generated in {FIGURES_DIR.resolve()}")


if __name__ == "__main__":
    generate_and_save_visualizations()
