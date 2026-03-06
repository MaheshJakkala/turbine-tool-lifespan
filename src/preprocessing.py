"""
preprocessing.py
----------------
Feature encoding, scaling, and train/test splitting for the
Turbine Tool Lifespan Prediction project.

The dataset is clean (zero missing values), so preprocessing focuses on:
  - Label encoding categorical manufacturing descriptors
  - MinMaxScaling features AND target (important for Gradient Boosting stability)
  - Train/test splitting for both regression and classification tasks

Usage:
    from src.preprocessing import prepare_regression_data, prepare_classification_data
    X_train, X_test, y_train, y_test = prepare_regression_data("data/COMP1801_Coursework_Dataset.csv")
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split

# Categorical columns requiring label encoding
CATEGORICAL_COLS = ["partType", "microstructure", "seedLocation", "castType"]

# Lifespan threshold for binary classification
LIFESPAN_THRESHOLD = 1500


def load_data(filepath: str) -> pd.DataFrame:
    """Load dataset and confirm it matches expected schema."""
    df = pd.read_csv(filepath)
    assert df.isnull().sum().sum() == 0, "Unexpected missing values in dataset"
    assert "Lifespan" in df.columns, "Target column 'Lifespan' not found"
    print(f"Loaded {len(df)} records with {df.shape[1]} columns.")
    print(f"No missing values confirmed.")
    return df


def label_encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Label encode the 4 categorical manufacturing descriptor columns.
    Uses a fresh LabelEncoder per column (intentional for independence).

    Encoding:
        partType:       Blade=0, Block=1, Nozzle=2
        microstructure: colGrain=0, equiGrain=1, singleGrain=2
        seedLocation:   varies by unique values in dataset
        castType:       varies by unique values in dataset
    """
    df = df.copy()
    encoder = LabelEncoder()
    for col in CATEGORICAL_COLS:
        df[col] = encoder.fit_transform(df[col])
    return df


def prepare_regression_data(
    filepath: str,
    test_size: float = 0.2,
    random_state: int = 42,
    scale: bool = True
):
    """
    Full preprocessing for regression task (predict exact Lifespan).

    Steps:
        1. Load data
        2. Label encode categoricals
        3. Split features / target
        4. Train/test split
        5. Optionally: MinMaxScale features AND target

    Args:
        filepath: path to the CSV dataset
        test_size: fraction for test split (default 0.2)
        random_state: reproducibility seed
        scale: if True, apply MinMaxScaler to X and y

    Returns:
        X_train, X_test, y_train, y_test,
        and optionally X_train_scaled, X_test_scaled, Y_train_scaled, Y_test_scaled
    """
    df = load_data(filepath)
    df = label_encode_categoricals(df)

    y = df["Lifespan"]
    X = df.drop("Lifespan", axis=1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    if not scale:
        return X_train, X_test, y_train, y_test

    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Scale target too — important for GB convergence and cross-model MSE comparison
    y_scaler = MinMaxScaler()
    Y_train_scaled = y_scaler.fit_transform(y_train.values.reshape(-1, 1))
    Y_test_scaled = y_scaler.transform(y_test.values.reshape(-1, 1))

    return (
        X_train, X_test, y_train, y_test,
        X_train_scaled, X_test_scaled,
        Y_train_scaled, Y_test_scaled
    )


def prepare_classification_data(
    filepath: str,
    threshold: int = LIFESPAN_THRESHOLD,
    test_size: float = 0.2,
    random_state: int = 42
):
    """
    Full preprocessing for binary classification task.

    Binary label:
        0  →  Lifespan <= threshold (below maintenance threshold)
        1  →  Lifespan >  threshold (above maintenance threshold)

    The threshold of 1,500 was validated by Agglomerative Clustering
    silhouette analysis, confirming k=2 is the natural cluster count.

    Steps:
        1. Load data
        2. Create binary label from Lifespan
        3. MinMaxScale all numerical columns
        4. Label encode categoricals
        5. Drop Lifespan (used only for labelling)
        6. Train/test split

    Returns:
        X_train, X_test, y_train, y_test
    """
    df = load_data(filepath)

    # Create binary target from Lifespan
    df["1500_labels"] = (df["Lifespan"] > threshold).astype(int)

    # Scale numerical columns (including Lifespan before dropping)
    numerical_cols = df.select_dtypes(exclude=["object"]).columns
    scaler = MinMaxScaler()
    df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

    # Label encode categoricals
    encoder = LabelEncoder()
    for col in CATEGORICAL_COLS:
        df[col] = encoder.fit_transform(df[col])

    # Drop Lifespan — label already created
    df = df.drop("Lifespan", axis=1)

    X = df.drop("1500_labels", axis=1)
    y = df["1500_labels"]

    return train_test_split(X, y, test_size=test_size, random_state=random_state)
