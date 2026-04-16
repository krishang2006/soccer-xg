"""Feature engineering for shot-quality xG model."""

import numpy as np
import pandas as pd

# StatsBomb pitch: 120 x 80 yards
# Goal center at (120, 40), goalposts at (120, 36) and (120, 44)
GOAL_CENTER = np.array([120.0, 40.0])
POST_LEFT = np.array([120.0, 36.0])
POST_RIGHT = np.array([120.0, 44.0])


def compute_distance_to_goal(x: pd.Series, y: pd.Series) -> pd.Series:
    """Euclidean distance from shot location to goal center."""
    return np.sqrt((120.0 - x) ** 2 + (40.0 - y) ** 2)


def compute_angle_to_goal(x: pd.Series, y: pd.Series) -> pd.Series:
    """Angle in degrees subtended by the two goalposts from the shot location."""
    # Vectors from shot to each post
    v1_x = 120.0 - x
    v1_y = 36.0 - y
    v2_x = 120.0 - x
    v2_y = 44.0 - y

    # Dot product and magnitudes
    dot = v1_x * v2_x + v1_y * v2_y
    mag1 = np.sqrt(v1_x**2 + v1_y**2)
    mag2 = np.sqrt(v2_x**2 + v2_y**2)

    cos_angle = np.clip(dot / (mag1 * mag2 + 1e-10), -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add all engineered features to the shot dataframe."""
    df = df.copy()

    df["distance_to_goal"] = compute_distance_to_goal(df["x"], df["y"])
    df["angle_to_goal"] = compute_angle_to_goal(df["x"], df["y"])

    # Encode body_part as dummies (drop 'Foot' as baseline)
    df["is_header"] = (df["body_part"] == "Head").astype(int)
    df["is_other_body"] = (df["body_part"] == "Other").astype(int)

    # Encode shot_technique as dummies (drop 'Normal' as baseline)
    technique_dummies = pd.get_dummies(df["shot_technique"], prefix="tech")
    # Drop 'Normal' if present to avoid multicollinearity
    if "tech_Normal" in technique_dummies.columns:
        technique_dummies = technique_dummies.drop(columns=["tech_Normal"])
    df = pd.concat([df, technique_dummies], axis=1)

    # Boolean features to int
    df["under_pressure"] = df["under_pressure"].astype(int)
    df["open_play"] = df["open_play"].astype(int)
    df["preceding_pass"] = df["preceding_pass"].astype(int)

    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return the list of feature column names used for modeling."""
    base_features = [
        "distance_to_goal",
        "angle_to_goal",
        "is_header",
        "is_other_body",
        "under_pressure",
        "open_play",
        "preceding_pass",
        "game_state",
        "minute",
        "x",
        "y",
    ]
    # Add technique dummies
    tech_cols = [c for c in df.columns if c.startswith("tech_")]
    return base_features + tech_cols


if __name__ == "__main__":
    from data_loader import load_all_shots

    df = load_all_shots()
    df = engineer_features(df)
    features = get_feature_columns(df)
    print(f"Features ({len(features)}):")
    for f in features:
        print(f"  {f}")
    print(f"\nDataset shape: {df.shape}")
    print(f"Goal rate: {df['is_goal'].mean():.3f}")
    print(f"\nFeature stats:")
    print(df[features].describe().T[["mean", "std", "min", "max"]])
