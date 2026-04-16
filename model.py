"""Train, evaluate, and persist xG models."""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    roc_auc_score,
    log_loss,
    brier_score_loss,
    roc_curve,
)
from sklearn.calibration import calibration_curve
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

MODEL_DIR = Path(__file__).resolve().parent / "saved_models"


def split_data(df: pd.DataFrame, feature_cols: list[str], target: str = "is_goal"):
    """80/20 stratified train/test split."""
    X = df[feature_cols].values
    y = df[target].values
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def train_logistic_regression(X_train, y_train):
    """Train a logistic regression baseline."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_scaled, y_train)
    return model, scaler


def train_random_forest(X_train, y_train):
    """Train a random forest classifier."""
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=20,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train):
    """Train XGBoost with cross-validated hyperparameter tuning."""
    param_grid = {
        "n_estimators": [200, 400],
        "max_depth": [4, 6, 8],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.7, 0.9],
    }
    base = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    grid = GridSearchCV(
        base,
        param_grid,
        cv=5,
        scoring="roc_auc",
        n_jobs=-1,
        verbose=1,
    )
    grid.fit(X_train, y_train)
    print(f"Best XGBoost params: {grid.best_params_}")
    print(f"Best CV AUC: {grid.best_score_:.4f}")
    return grid.best_estimator_


def evaluate_model(model, X_test, y_test, scaler=None):
    """Compute evaluation metrics for a trained model."""
    X = scaler.transform(X_test) if scaler else X_test
    y_prob = model.predict_proba(X)[:, 1]

    auc = roc_auc_score(y_test, y_prob)
    ll = log_loss(y_test, y_prob)
    brier = brier_score_loss(y_test, y_prob)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    cal_true, cal_pred = calibration_curve(y_test, y_prob, n_bins=10, strategy="uniform")

    return {
        "auc": auc,
        "log_loss": ll,
        "brier_score": brier,
        "fpr": fpr,
        "tpr": tpr,
        "cal_true": cal_true,
        "cal_pred": cal_pred,
        "y_prob": y_prob,
    }


def evaluate_statsbomb_xg(df_test: pd.DataFrame):
    """Evaluate StatsBomb's built-in xG as a baseline."""
    y_test = df_test["is_goal"].values
    y_prob = df_test["statsbomb_xg"].values

    auc = roc_auc_score(y_test, y_prob)
    ll = log_loss(y_test, y_prob)
    brier = brier_score_loss(y_test, y_prob)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    cal_true, cal_pred = calibration_curve(y_test, y_prob, n_bins=10, strategy="uniform")

    return {
        "auc": auc,
        "log_loss": ll,
        "brier_score": brier,
        "fpr": fpr,
        "tpr": tpr,
        "cal_true": cal_true,
        "cal_pred": cal_pred,
        "y_prob": y_prob,
    }


def save_artifacts(
    xgb_model,
    rf_model,
    lr_model,
    lr_scaler,
    feature_cols: list[str],
    metrics: dict,
    df: pd.DataFrame,
):
    """Save trained models, feature list, metrics, and processed data."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(xgb_model, MODEL_DIR / "xgb_model.pkl")
    joblib.dump(rf_model, MODEL_DIR / "rf_model.pkl")
    joblib.dump(lr_model, MODEL_DIR / "lr_model.pkl")
    joblib.dump(lr_scaler, MODEL_DIR / "lr_scaler.pkl")
    joblib.dump(feature_cols, MODEL_DIR / "feature_cols.pkl")
    joblib.dump(metrics, MODEL_DIR / "metrics.pkl")
    df.to_parquet(MODEL_DIR / "shots_processed.parquet", index=False)

    print(f"Artifacts saved to {MODEL_DIR}")


def load_artifacts():
    """Load all saved artifacts."""
    return {
        "xgb_model": joblib.load(MODEL_DIR / "xgb_model.pkl"),
        "rf_model": joblib.load(MODEL_DIR / "rf_model.pkl"),
        "lr_model": joblib.load(MODEL_DIR / "lr_model.pkl"),
        "lr_scaler": joblib.load(MODEL_DIR / "lr_scaler.pkl"),
        "feature_cols": joblib.load(MODEL_DIR / "feature_cols.pkl"),
        "metrics": joblib.load(MODEL_DIR / "metrics.pkl"),
        "shots_df": pd.read_parquet(MODEL_DIR / "shots_processed.parquet"),
    }
