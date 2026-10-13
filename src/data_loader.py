"""
Data loader and preprocessing module for Bank Customer Churn dataset.
Handles schema validation, feature engineering integration, and stratified splitting.
"""

import sys
from pathlib import Path
from typing import Tuple, Optional

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_PATH,
    ID_COLS,
    TARGET_COL,
    TEST_SIZE,
    RANDOM_STATE,
)
from src.feature_engineering import add_engineered_features


def load_raw_data(filepath: Optional[Path] = None) -> pd.DataFrame:
    """Loads raw dataset from CSV with verification."""
    path = filepath or DATA_PATH
    if not Path(path).exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    df = pd.read_csv(path)
    return df


def preprocess_data(df: pd.DataFrame, is_inference: bool = False) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """
    Cleans raw dataframe, drops non-informative identifiers, applies feature engineering.
    Returns:
        X (DataFrame with features)
        y (Series with target, or None if is_inference=True)
    """
    df_clean = df.copy()

    # Drop ID / non-informative columns if present
    cols_to_drop = [c for c in ID_COLS if c in df_clean.columns]
    if cols_to_drop:
        df_clean = df_clean.drop(columns=cols_to_drop)

    # Apply feature engineering
    df_clean = add_engineered_features(df_clean)

    if not is_inference and TARGET_COL in df_clean.columns:
        y = df_clean[TARGET_COL].astype(int)
        X = df_clean.drop(columns=[TARGET_COL])
        return X, y
    else:
        return df_clean, None


def get_train_test_data(
    filepath: Optional[Path] = None,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Loads raw data, preprocesses, and executes stratified train-test split.
    Preserves class balance between churned and retained customers.
    """
    raw_df = load_raw_data(filepath)
    X, y = preprocess_data(raw_df, is_inference=False)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_train_test_data()
    print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    print(f"X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")
    print(f"Train Churn Rate: {y_train.mean():.4f}, Test Churn Rate: {y_test.mean():.4f}")
