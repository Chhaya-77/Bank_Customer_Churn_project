"""
Automated unit and integration test suite for Bank Customer Churn Pipeline.
Verifies data loading, feature engineering, model inference, SHAP explanations,
and edge case stability.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import numpy as np
import pandas as pd
import joblib

from src.config import MODELS_DIR, DATA_PATH
from src.data_loader import load_raw_data, preprocess_data, get_train_test_data
from src.feature_engineering import add_engineered_features
from src.explainability import ChurnExplainer


def test_raw_data_loading():
    """Verifies raw CSV loads correctly with expected columns."""
    df = load_raw_data(DATA_PATH)
    assert not df.empty
    assert len(df) == 10000
    assert "Exited" in df.columns
    assert "CreditScore" in df.columns
    assert "Geography" in df.columns


def test_feature_engineering_ratios():
    """Verifies engineered features are computed correctly."""
    sample = pd.DataFrame([{
        "CreditScore": 700,
        "Geography": "Germany",
        "Gender": "Female",
        "Age": 40,
        "Tenure": 4,
        "Balance": 100000.0,
        "NumOfProducts": 2,
        "HasCrCard": 1,
        "IsActiveMember": 1,
        "EstimatedSalary": 50000.0,
    }])
    engineered = add_engineered_features(sample)

    assert "BalanceSalaryRatio" in engineered.columns
    assert np.isclose(engineered["BalanceSalaryRatio"].iloc[0], 2.0, atol=1e-3)
    assert "ProductDensity" in engineered.columns
    assert np.isclose(engineered["ProductDensity"].iloc[0], 2 / 5.0, atol=1e-3)
    assert "EngagementProductInteraction" in engineered.columns
    assert engineered["EngagementProductInteraction"].iloc[0] == 2
    assert "ZeroBalance" in engineered.columns
    assert engineered["ZeroBalance"].iloc[0] == 0


def test_feature_engineering_edge_cases():
    """Verifies resilience against zero balance, zero salary, zero tenure."""
    edge_sample = pd.DataFrame([{
        "CreditScore": 350,
        "Geography": "France",
        "Gender": "Male",
        "Age": 18,
        "Tenure": 0,
        "Balance": 0.0,
        "NumOfProducts": 1,
        "HasCrCard": 0,
        "IsActiveMember": 0,
        "EstimatedSalary": 0.0,
    }])
    engineered = add_engineered_features(edge_sample)
    assert not np.isnan(engineered["BalanceSalaryRatio"].iloc[0])
    assert not np.isinf(engineered["BalanceSalaryRatio"].iloc[0])
    assert engineered["ZeroBalance"].iloc[0] == 1


def test_model_pipeline_inference():
    """Verifies that best model loads and makes probability predictions between 0 and 1."""
    pipe = joblib.load(MODELS_DIR / "best_model.joblib")
    sample = pd.DataFrame([{
        "CreditScore": 650,
        "Geography": "France",
        "Gender": "Female",
        "Age": 38,
        "Tenure": 5,
        "Balance": 75000.0,
        "NumOfProducts": 2,
        "HasCrCard": 1,
        "IsActiveMember": 1,
        "EstimatedSalary": 100000.0,
    }])
    sample_feat = add_engineered_features(sample)
    prob = pipe.predict_proba(sample_feat)[0, 1]

    assert 0.0 <= prob <= 1.0


def test_shap_explainer_local():
    """Verifies local SHAP explanation outputs."""
    explainer = ChurnExplainer()
    sample = pd.DataFrame([{
        "CreditScore": 600,
        "Geography": "Germany",
        "Gender": "Male",
        "Age": 55,
        "Tenure": 2,
        "Balance": 120000.0,
        "NumOfProducts": 3,
        "HasCrCard": 1,
        "IsActiveMember": 0,
        "EstimatedSalary": 80000.0,
    }])
    res = explainer.explain_local(sample)

    assert "churn_probability" in res
    assert "top_risk_drivers" in res
    assert "top_retention_drivers" in res
    assert len(res["top_risk_drivers"]) > 0


if __name__ == "__main__":
    pytest.main(["-v", __file__])
