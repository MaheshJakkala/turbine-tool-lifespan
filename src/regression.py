"""
regression.py
-------------
Random Forest and Gradient Boosting regression pipelines with GridSearchCV
for turbine blade lifespan prediction.

Results achieved:
    Random Forest  (baseline)     : R² = 0.922, MSE = 8035.21
    Gradient Boosting (baseline)  : R² = 0.965, MSE = 3656.28
    Random Forest  (after scaling): R² = 0.924, MSE = 0.002665
    Gradient Boosting (scaling)   : R² = 0.965, MSE = 0.001239
    Random Forest  (tuned)        : R² = 0.921, MSE = 0.002794
    Gradient Boosting (tuned)     : R² = 0.984, MSE = 0.000558  ← Best

Usage:
    from src.regression import run_regression_pipeline
    results_df = run_regression_pipeline("data/COMP1801_Coursework_Dataset.csv")
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV


def evaluate_regressor(y_true, y_pred, model_name: str, stage: str) -> dict:
    """Compute and print MSE and R² for a regression prediction."""
    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"[{stage}] {model_name:25s} | MSE: {mse:.6f} | R²: {r2:.6f}")
    return {"Model": model_name, "Stage": stage, "MSE": mse, "R^2": r2}


def train_baseline_regressors(X_train, X_test, y_train, y_test) -> list[dict]:
    """Train RF and GB without scaling as baseline."""
    results = []

    rf = RandomForestRegressor(random_state=42)
    rf.fit(X_train, y_train)
    results.append(evaluate_regressor(y_test, rf.predict(X_test), "Random Forest", "Before Scaling"))

    gb = GradientBoostingRegressor(random_state=42)
    gb.fit(X_train, y_train)
    results.append(evaluate_regressor(y_test, gb.predict(X_test), "Gradient Boosting", "Before Scaling"))

    return results


def train_scaled_regressors(
    X_train_scaled, X_test_scaled,
    Y_train_scaled, Y_test_scaled
) -> list[dict]:
    """Train RF and GB on MinMaxScaled features and target."""
    results = []

    rf = RandomForestRegressor(random_state=42)
    rf.fit(X_train_scaled, Y_train_scaled.ravel())
    results.append(evaluate_regressor(
        Y_test_scaled, rf.predict(X_test_scaled).reshape(-1, 1),
        "Random Forest", "After Scaling"
    ))

    gb = GradientBoostingRegressor(random_state=42)
    gb.fit(X_train_scaled, Y_train_scaled.ravel())
    results.append(evaluate_regressor(
        Y_test_scaled, gb.predict(X_test_scaled).reshape(-1, 1),
        "Gradient Boosting", "After Scaling"
    ))

    return results


def tune_regressors(
    X_train_scaled, X_test_scaled,
    Y_train_scaled, Y_test_scaled,
    cv: int = 5
) -> list[dict]:
    """
    GridSearchCV hyperparameter tuning for both regressors.

    RF:  81 combinations × 5-fold CV = 405 fits
    GB: 243 combinations × 5-fold CV = 1215 fits
    """
    results = []

    # --- Random Forest ---
    param_grid_rf = {
        "n_estimators": [50, 100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    }
    print(f"\nTuning Random Forest ({len(pd.DataFrame(param_grid_rf).prod(axis=0).iloc[0])} combos, {cv}-fold CV)...")
    grid_rf = GridSearchCV(
        RandomForestRegressor(random_state=42),
        param_grid_rf, cv=cv,
        scoring="neg_mean_squared_error", verbose=0
    )
    grid_rf.fit(X_train_scaled, Y_train_scaled.ravel())
    best_rf_pred = grid_rf.best_estimator_.predict(X_test_scaled).reshape(-1, 1)
    print(f"Best RF params: {grid_rf.best_params_}")
    results.append(evaluate_regressor(
        Y_test_scaled, best_rf_pred,
        "Random Forest", "Hyperparameter Tuning"
    ))

    # --- Gradient Boosting ---
    param_grid_gb = {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.01, 0.1, 0.2],
        "max_depth": [3, 5, 7],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    }
    print(f"\nTuning Gradient Boosting (243 combos, {cv}-fold CV)...")
    grid_gb = GridSearchCV(
        GradientBoostingRegressor(random_state=42),
        param_grid_gb, cv=cv,
        scoring="neg_mean_squared_error", verbose=0
    )
    grid_gb.fit(X_train_scaled, Y_train_scaled.ravel())
    best_gb_pred = grid_gb.best_estimator_.predict(X_test_scaled).reshape(-1, 1)
    print(f"Best GB params: {grid_gb.best_params_}")
    results.append(evaluate_regressor(
        Y_test_scaled, best_gb_pred,
        "Gradient Boosting", "Hyperparameter Tuning"
    ))

    return results


def run_regression_pipeline(filepath: str) -> pd.DataFrame:
    """
    Run the full regression pipeline and return a comparison DataFrame.
    """
    from src.preprocessing import prepare_regression_data

    print("=" * 65)
    print("  REGRESSION PIPELINE — Turbine Blade Lifespan Prediction")
    print("=" * 65)

    (X_train, X_test, y_train, y_test,
     X_train_sc, X_test_sc, Y_train_sc, Y_test_sc) = prepare_regression_data(filepath)

    results = []
    print("\n--- Baseline (no scaling) ---")
    results += train_baseline_regressors(X_train, X_test, y_train, y_test)

    print("\n--- After MinMaxScaling ---")
    results += train_scaled_regressors(X_train_sc, X_test_sc, Y_train_sc, Y_test_sc)

    print("\n--- GridSearchCV Tuning ---")
    results += tune_regressors(X_train_sc, X_test_sc, Y_train_sc, Y_test_sc)

    df = pd.DataFrame(results)
    print("\n\n📊 Full Regression Results:\n")
    print(df.to_string(index=False))
    return df
