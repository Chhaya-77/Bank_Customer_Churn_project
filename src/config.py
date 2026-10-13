"""
Configuration module for Bank Customer Churn Predictive Modeling and Risk Scoring.
Defines dataset columns, paths, hyperparameters, and risk thresholds.
"""

from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "European_Bank.csv"
MODELS_DIR = BASE_DIR / "models"
FIGURES_DIR = BASE_DIR / "figures"
REPORTS_DIR = BASE_DIR

# Raw Column Definitions
ID_COLS = ["CustomerId", "Surname", "Year"]
TARGET_COL = "Exited"

CATEGORICAL_COLS = ["Geography", "Gender"]

NUMERICAL_COLS = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]

# Engineered Feature Names
ENGINEERED_COLS = [
    "BalanceSalaryRatio",
    "ProductDensity",
    "EngagementProductInteraction",
    "CardActiveInteraction",
    "AgeTenureRatio",
    "AgeInactiveInteraction",
    "ZeroBalance",
    "CreditScoreAgeRatio",
    "MultiProductHighRisk",
]

ALL_FEATURE_COLS = NUMERICAL_COLS + CATEGORICAL_COLS + ENGINEERED_COLS

# Train-Test & CV Config
TEST_SIZE = 0.20
RANDOM_STATE = 42
CV_FOLDS = 5

# Risk Tier Thresholds
RISK_THRESHOLDS = {
    "Low": (0.00, 0.20),
    "Moderate": (0.20, 0.45),
    "High": (0.45, 0.70),
    "Critical": (0.70, 1.00),
}

# Retention Strategy Mapping
RETENTION_ACTIONS = {
    "Low": {
        "status": "Safe / Loyal Segment",
        "action": "Maintain standard service level and periodically offer cross-sell opportunities (wealth management, insurance) without aggressive outreach.",
        "priority": "Low",
        "color": "#10B981"  # Emerald green
    },
    "Moderate": {
        "status": "Monitoring Required",
        "action": "Deliver personalized digital engagement, promote second product adoption, and conduct proactive relationship check-ins via digital banking app.",
        "priority": "Medium",
        "color": "#F59E0B"  # Amber
    },
    "High": {
        "status": "Elevated Churn Risk",
        "action": "Assign dedicated relationship manager, offer preferential deposit rates or fee waivers, and assess product friction (especially in Germany/multi-product accounts).",
        "priority": "High",
        "color": "#F97316"  # Orange
    },
    "Critical": {
        "status": "Immediate Churn Hazard",
        "action": "Immediate executive outreach within 24-48 hours. Offer bespoke retention package (interest rate incentives, loan restructuring, executive banking perks).",
        "priority": "Urgent",
        "color": "#EF4444"  # Red
    }
}
