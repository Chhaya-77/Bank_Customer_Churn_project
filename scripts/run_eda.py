"""
Comprehensive Exploratory Data Analysis (EDA) module.
Analyzes churn distributions, bivariate risk patterns, demographic disparities,
and generates publication-quality EDA figures.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from src.config import DATA_PATH, FIGURES_DIR
from src.feature_engineering import add_engineered_features


def run_eda():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    df = pd.read_csv(DATA_PATH)
    df = add_engineered_features(df)

    # 1. Churn by Geography and Gender
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    geo_churn = df.groupby("Geography")["Exited"].mean().reset_index()
    sns.barplot(
        data=geo_churn,
        x="Geography",
        y="Exited",
        palette=["#3B82F6", "#EF4444", "#10B981"],
        ax=axes[0],
        edgecolor="black",
    )
    axes[0].set_title("Churn Rate by Geography (Market Risk)", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Churn Proportion", fontsize=11)
    axes[0].set_ylim(0, 0.40)
    for p in axes[0].patches:
        axes[0].annotate(f"{p.get_height():.1%}", (p.get_x() + p.get_width() / 2., p.get_height() + 0.01),
                         ha='center', fontsize=11, fontweight="bold")

    gender_churn = df.groupby("Gender")["Exited"].mean().reset_index()
    sns.barplot(
        data=gender_churn,
        x="Gender",
        y="Exited",
        palette=["#EC4899", "#3B82F6"],
        ax=axes[1],
        edgecolor="black",
    )
    axes[1].set_title("Churn Rate by Gender (Demographic Analysis)", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("Churn Proportion", fontsize=11)
    axes[1].set_ylim(0, 0.35)
    for p in axes[1].patches:
        axes[1].annotate(f"{p.get_height():.1%}", (p.get_x() + p.get_width() / 2., p.get_height() + 0.01),
                         ha='center', fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_geography_gender_churn.png", dpi=300)
    plt.close()

    # 2. Churn by NumOfProducts and Active Status
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    prod_churn = df.groupby("NumOfProducts")["Exited"].mean().reset_index()
    sns.barplot(
        data=prod_churn,
        x="NumOfProducts",
        y="Exited",
        palette=["#F59E0B", "#10B981", "#EF4444", "#991B1B"],
        ax=axes[0],
        edgecolor="black",
    )
    axes[0].set_title("Churn Rate by Number of Products Held", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Churn Proportion", fontsize=11)
    axes[0].set_ylim(0, 1.1)
    for p in axes[0].patches:
        axes[0].annotate(f"{p.get_height():.1%}", (p.get_x() + p.get_width() / 2., p.get_height() + 0.02),
                         ha='center', fontsize=11, fontweight="bold")

    active_churn = df.groupby("IsActiveMember")["Exited"].mean().reset_index()
    active_churn["Status"] = active_churn["IsActiveMember"].map({0: "Inactive Member", 1: "Active Member"})
    sns.barplot(
        data=active_churn,
        x="Status",
        y="Exited",
        palette=["#EF4444", "#10B981"],
        ax=axes[1],
        edgecolor="black",
    )
    axes[1].set_title("Churn Rate by Activity Indicator", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("Churn Proportion", fontsize=11)
    axes[1].set_ylim(0, 0.35)
    for p in axes[1].patches:
        axes[1].annotate(f"{p.get_height():.1%}", (p.get_x() + p.get_width() / 2., p.get_height() + 0.01),
                         ha='center', fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_products_activity_churn.png", dpi=300)
    plt.close()

    # 3. Age Distribution by Churn Status
    plt.figure(figsize=(9, 5))
    sns.kdeplot(df[df["Exited"] == 0]["Age"], label="Retained Customers", fill=True, color="#10B981", alpha=0.35, lw=2)
    sns.kdeplot(df[df["Exited"] == 1]["Age"], label="Churned Customers", fill=True, color="#EF4444", alpha=0.35, lw=2)
    plt.title("Age Density Distribution: Retained vs Churned Customers", fontsize=13, fontweight="bold")
    plt.xlabel("Customer Age (Years)", fontsize=11)
    plt.ylabel("Density", fontsize=11)
    plt.axvline(x=df[df["Exited"] == 1]["Age"].median(), color="#B91C1C", linestyle="--", label=f"Median Churn Age ({df[df['Exited'] == 1]['Age'].median():.0f})")
    plt.axvline(x=df[df["Exited"] == 0]["Age"].median(), color="#047857", linestyle="--", label=f"Median Retained Age ({df[df['Exited'] == 0]['Age'].median():.0f})")
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_age_distribution.png", dpi=300)
    plt.close()

    # 4. Feature Correlation Matrix
    numeric_cols = [
        "CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
        "HasCrCard", "IsActiveMember", "EstimatedSalary",
        "BalanceSalaryRatio", "ProductDensity", "AgeInactiveInteraction", "Exited"
    ]
    corr = df[numeric_cols].corr()

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, cbar=True, square=True,
                annot_kws={"size": 9})
    plt.title("Key Features Correlation Matrix (Including Engineered Variables)", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_correlation_matrix.png", dpi=300)
    plt.close()

    print("EDA Visualizations successfully generated in figures/")


if __name__ == "__main__":
    run_eda()
