"""Shared preprocessing + feature engineering for Bank Customer Churn.
Supports both training pipeline and the Streamlit dashboard for real-time inference.
"""
import pandas as pd
from src.feature_engineering import add_engineered_features

DROP_COLS = ["Year", "CustomerId", "Surname"]
TARGET = "Exited"
GEOGRAPHIES = ["France", "Germany", "Spain"]
GENDERS = ["Female", "Male"]

RAW_FEATURES = [
    "CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
    "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"
]

FEATURE_ORDER = [
    "CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard",
    "IsActiveMember", "EstimatedSalary",
    "BalanceSalaryRatio", "ProductDensity", "EngagementProductInteraction",
    "CardActiveInteraction", "AgeTenureRatio", "AgeInactiveInteraction",
    "ZeroBalance", "CreditScoreAgeRatio", "MultiProductHighRisk",
    "Geography", "Gender"
]

PRETTY = {
    "CreditScore": "Credit score",
    "Age": "Age",
    "Tenure": "Tenure (years)",
    "Balance": "Account balance",
    "NumOfProducts": "Number of products",
    "HasCrCard": "Has credit card",
    "IsActiveMember": "Active member",
    "EstimatedSalary": "Estimated salary",
    "BalanceSalaryRatio": "Balance-to-salary ratio",
    "ProductDensity": "Product density (products / tenure)",
    "EngagementProductInteraction": "Engagement x products",
    "CardActiveInteraction": "Card x active member",
    "AgeTenureRatio": "Tenure / age ratio",
    "AgeInactiveInteraction": "Age x inactive",
    "ZeroBalance": "Zero balance flag",
    "CreditScoreAgeRatio": "Credit score / age",
    "MultiProductHighRisk": "3+ products flag",
    "Geography_France": "Geography: France",
    "Geography_Germany": "Geography: Germany",
    "Geography_Spain": "Geography: Spain",
    "Gender_Male": "Gender: Male",
}


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Prepares raw customer input DataFrame for model inference."""
    clean = raw.copy()
    drop_list = [c for c in DROP_COLS + [TARGET] if c in clean.columns]
    if drop_list:
        clean = clean.drop(columns=drop_list)
    return add_engineered_features(clean)
