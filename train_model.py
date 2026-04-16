"""Script to train all models and save artifacts to disk.

Run this once before launching the Streamlit app:
    python train_model.py
"""

import sys
import time

import numpy as np
import pandas as pd

from data_loader import load_all_shots
from feature_engineering import engineer_features, get_feature_columns
from model import (
    split_data,
    train_logistic_regression,
    train_random_forest,
    train_xgboost,
    evaluate_model,
    evaluate_statsbomb_xg,
    save_artifacts,
)


def main():
    print("=" * 60)
    print("Beyond xG — Training Pipeline")
    print("=" * 60)

    # 1. Load data
    print("\n[1/5] Loading shot data...")
    t0 = time.time()
    df = load_all_shots()
    print(f"  Done in {time.time() - t0:.1f}s")

    # 2. Feature engineering
    print("\n[2/5] Engineering features...")
    df = engineer_features(df)
    feature_cols = get_feature_columns(df)
    print(f"  Features: {feature_cols}")
    print(f"  Dataset: {len(df)} shots, {df['is_goal'].sum()} goals ({df['is_goal'].mean():.1%} conversion)")

    # 3. Split
    print("\n[3/5] Splitting data (80/20 stratified)...")
    X_train, X_test, y_train, y_test = split_data(df, feature_cols)
    print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

    # Build test DataFrame for StatsBomb xG evaluation
    test_indices = df.index[~df.index.isin(
        df.sample(frac=0.8, random_state=42).index
    )]
    # Reconstruct properly using same random state
    from sklearn.model_selection import train_test_split
    _, df_test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["is_goal"])

    # 4. Train models
    print("\n[4/5] Training models...")

    print("  Training Logistic Regression...")
    t0 = time.time()
    lr_model, lr_scaler = train_logistic_regression(X_train, y_train)
    print(f"    Done in {time.time() - t0:.1f}s")

    print("  Training Random Forest...")
    t0 = time.time()
    rf_model = train_random_forest(X_train, y_train)
    print(f"    Done in {time.time() - t0:.1f}s")

    print("  Training XGBoost (with grid search CV)...")
    t0 = time.time()
    xgb_model = train_xgboost(X_train, y_train)
    print(f"    Done in {time.time() - t0:.1f}s")

    # 5. Evaluate
    print("\n[5/5] Evaluating models...")
    metrics = {}
    metrics["Logistic Regression"] = evaluate_model(lr_model, X_test, y_test, scaler=lr_scaler)
    metrics["Random Forest"] = evaluate_model(rf_model, X_test, y_test)
    metrics["XGBoost"] = evaluate_model(xgb_model, X_test, y_test)
    metrics["StatsBomb xG"] = evaluate_statsbomb_xg(df_test)

    print("\n" + "=" * 60)
    print(f"{'Model':<25} {'AUC':>8} {'Log Loss':>10} {'Brier':>8}")
    print("-" * 60)
    for name, m in metrics.items():
        print(f"{name:<25} {m['auc']:>8.4f} {m['log_loss']:>10.4f} {m['brier_score']:>8.4f}")
    print("=" * 60)

    # Save everything
    print("\nSaving artifacts...")
    save_artifacts(xgb_model, rf_model, lr_model, lr_scaler, feature_cols, metrics, df)
    print("\nDone! Run the app with:  streamlit run app.py")


if __name__ == "__main__":
    main()
