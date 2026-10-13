"""
Feature engineering module for Bank Customer Churn prediction.
Constructs domain-specific banking ratios, customer engagement metrics,
and interaction features.
"""

import numpy as np
import pandas as pd


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies feature engineering to the input DataFrame.
    Returns a new DataFrame with engineered features appended.
    """
    df_out = df.copy()

    # 1. Balance-to-Salary Ratio:
    # Measures the proportion of account balance relative to annual income.
    # High ratio indicates high customer net worth exposure to the bank.
    salary_safe = np.where(df_out["EstimatedSalary"] <= 0, 1.0, df_out["EstimatedSalary"])
    df_out["BalanceSalaryRatio"] = df_out["Balance"] / salary_safe

    # 2. Product Density Indicator:
    # Products held relative to customer tenure with the bank.
    df_out["ProductDensity"] = df_out["NumOfProducts"] / (df_out["Tenure"] + 1.0)

    # 3. Engagement-Product Interaction:
    # Interaction between active digital/branch membership and number of products.
    # Active customers with multiple products have different churn dynamics than inactive ones.
    df_out["EngagementProductInteraction"] = df_out["IsActiveMember"] * df_out["NumOfProducts"]

    # 4. Card-Active Interaction:
    # Active member who also holds a credit card.
    df_out["CardActiveInteraction"] = df_out["HasCrCard"] * df_out["IsActiveMember"]

    # 5. Age-Tenure Interaction Features:
    # Tenure relative to age: Proportion of adult life spent with the bank.
    df_out["AgeTenureRatio"] = df_out["Tenure"] / (df_out["Age"] + 1e-5)

    # Inactivity penalty scaling with age (older inactive customers have very high churn rates).
    df_out["AgeInactiveInteraction"] = df_out["Age"] * (1 - df_out["IsActiveMember"])

    # 6. Zero Balance Indicator:
    # Flag indicating whether customer has 0 balance (frequent in France/Spain).
    df_out["ZeroBalance"] = (df_out["Balance"] == 0).astype(int)

    # 7. Credit Score to Age Ratio:
    # Normalizes credit score across customer life stages.
    df_out["CreditScoreAgeRatio"] = df_out["CreditScore"] / (df_out["Age"] + 1e-5)

    # 8. Multi-Product High Risk Flag:
    # In European banking data, holding 3 or 4 products has >80% churn rate.
    df_out["MultiProductHighRisk"] = (df_out["NumOfProducts"] >= 3).astype(int)

    return df_out
