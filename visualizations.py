"""All plotting functions for the xG project."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.colors import Normalize
from mplsoccer import VerticalPitch, Pitch

matplotlib.use("Agg")

# Consistent color scheme
COLORS = {
    "goal": "#2ecc71",
    "saved": "#e74c3c",
    "missed": "#95a5a6",
    "blocked": "#7f8c8d",
    "primary": "#3498db",
    "secondary": "#e67e22",
    "accent": "#9b59b6",
    "xgb": "#3498db",
    "rf": "#e67e22",
    "lr": "#9b59b6",
    "statsbomb": "#e74c3c",
    "bg": "#1a1a2e",
    "text": "#eaeaea",
}

OUTCOME_COLORS = {
    "Goal": COLORS["goal"],
    "Saved": COLORS["saved"],
    "Off T": COLORS["missed"],
    "Wayward": COLORS["missed"],
    "Blocked": COLORS["blocked"],
    "Post": COLORS["missed"],
    "Saved Off Target": COLORS["saved"],
    "Saved to Post": COLORS["saved"],
}


def style_dark(fig, ax):
    """Apply dark theme to figure and axes."""
    fig.patch.set_facecolor(COLORS["bg"])
    if isinstance(ax, np.ndarray):
        for a in ax.flat:
            a.set_facecolor(COLORS["bg"])
    else:
        ax.set_facecolor(COLORS["bg"])


def plot_shot_map(df: pd.DataFrame, title: str = "Shot Map"):
    """Plot shots on a vertical pitch, colored by outcome, sized by xG."""
    pitch = VerticalPitch(
        pitch_type="statsbomb",
        pitch_color=COLORS["bg"],
        line_color="#cccccc",
        linewidth=1,
        half=True,
    )
    fig, ax = pitch.draw(figsize=(8, 8))
    fig.patch.set_facecolor(COLORS["bg"])

    for outcome, group in df.groupby("outcome"):
        color = OUTCOME_COLORS.get(outcome, COLORS["missed"])
        sizes = group["statsbomb_xg"] * 400 + 20
        pitch.scatter(
            group["x"],
            group["y"],
            ax=ax,
            s=sizes,
            c=color,
            alpha=0.7,
            edgecolors="white",
            linewidth=0.5,
            label=outcome,
            zorder=3,
        )

    ax.legend(
        loc="lower left",
        fontsize=9,
        facecolor=COLORS["bg"],
        edgecolor="#555",
        labelcolor=COLORS["text"],
        framealpha=0.9,
    )
    ax.set_title(title, color=COLORS["text"], fontsize=14, fontweight="bold", pad=10)
    plt.tight_layout()
    return fig


def plot_single_shot(x, y, xg_pred, sbxg, body_part="Foot"):
    """Plot a single shot location on a half pitch with xG annotation."""
    pitch = VerticalPitch(
        pitch_type="statsbomb",
        pitch_color=COLORS["bg"],
        line_color="#cccccc",
        linewidth=1,
        half=True,
    )
    fig, ax = pitch.draw(figsize=(6, 6))
    fig.patch.set_facecolor(COLORS["bg"])

    color = COLORS["primary"] if xg_pred > sbxg else COLORS["secondary"]
    pitch.scatter(
        [x], [y], ax=ax, s=300, c=color, edgecolors="white", linewidth=2, zorder=5
    )

    label = f"Your xG: {xg_pred:.3f}\nStatsBomb xG: {sbxg:.3f}"
    ax.text(
        y, x - 3, label,
        ha="center", va="top",
        fontsize=11, color=COLORS["text"],
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#2c2c54", edgecolor="#555"),
    )

    ax.set_title(
        "Shot Location",
        color=COLORS["text"],
        fontsize=14,
        fontweight="bold",
        pad=10,
    )
    plt.tight_layout()
    return fig


def plot_roc_curves(metrics: dict):
    """Plot ROC curves for all models on the same axes."""
    fig, ax = plt.subplots(figsize=(8, 6))
    style_dark(fig, ax)

    model_styles = {
        "XGBoost": (COLORS["xgb"], "-", 2.5),
        "Random Forest": (COLORS["rf"], "--", 2),
        "Logistic Regression": (COLORS["lr"], "-.", 2),
        "StatsBomb xG": (COLORS["statsbomb"], ":", 2),
    }

    for name, m in metrics.items():
        color, ls, lw = model_styles.get(name, (COLORS["primary"], "-", 2))
        ax.plot(
            m["fpr"], m["tpr"],
            color=color, linestyle=ls, linewidth=lw,
            label=f'{name} (AUC={m["auc"]:.4f})',
        )

    ax.plot([0, 1], [0, 1], "w--", alpha=0.3, linewidth=1)
    ax.set_xlabel("False Positive Rate", color=COLORS["text"], fontsize=12)
    ax.set_ylabel("True Positive Rate", color=COLORS["text"], fontsize=12)
    ax.set_title("ROC Curves", color=COLORS["text"], fontsize=14, fontweight="bold")
    ax.legend(
        fontsize=10, facecolor=COLORS["bg"],
        edgecolor="#555", labelcolor=COLORS["text"],
    )
    ax.tick_params(colors=COLORS["text"])
    for spine in ax.spines.values():
        spine.set_color("#555")
    plt.tight_layout()
    return fig


def plot_calibration_curves(metrics: dict):
    """Plot calibration (reliability) diagrams."""
    fig, ax = plt.subplots(figsize=(8, 6))
    style_dark(fig, ax)

    model_styles = {
        "XGBoost": (COLORS["xgb"], "o"),
        "Random Forest": (COLORS["rf"], "s"),
        "Logistic Regression": (COLORS["lr"], "^"),
        "StatsBomb xG": (COLORS["statsbomb"], "D"),
    }

    for name, m in metrics.items():
        color, marker = model_styles.get(name, (COLORS["primary"], "o"))
        ax.plot(
            m["cal_pred"], m["cal_true"],
            color=color, marker=marker, markersize=6, linewidth=2,
            label=name,
        )

    ax.plot([0, 1], [0, 1], "w--", alpha=0.3, linewidth=1, label="Perfect calibration")
    ax.set_xlabel("Mean Predicted Probability", color=COLORS["text"], fontsize=12)
    ax.set_ylabel("Fraction of Positives", color=COLORS["text"], fontsize=12)
    ax.set_title(
        "Calibration Curves",
        color=COLORS["text"], fontsize=14, fontweight="bold",
    )
    ax.legend(
        fontsize=10, facecolor=COLORS["bg"],
        edgecolor="#555", labelcolor=COLORS["text"],
    )
    ax.tick_params(colors=COLORS["text"])
    for spine in ax.spines.values():
        spine.set_color("#555")
    plt.tight_layout()
    return fig


def plot_feature_importance(model, feature_names: list[str], model_name: str = "XGBoost"):
    """Horizontal bar chart of feature importances."""
    importances = model.feature_importances_
    indices = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(8, max(4, len(feature_names) * 0.35)))
    style_dark(fig, ax)

    color = COLORS["xgb"] if "XG" in model_name.upper() else COLORS["rf"]
    ax.barh(range(len(indices)), importances[indices], color=color, edgecolor="white", linewidth=0.5)
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices], color=COLORS["text"], fontsize=10)
    ax.set_xlabel("Feature Importance", color=COLORS["text"], fontsize=12)
    ax.set_title(
        f"{model_name} — Feature Importance",
        color=COLORS["text"], fontsize=14, fontweight="bold",
    )
    ax.tick_params(colors=COLORS["text"])
    for spine in ax.spines.values():
        spine.set_color("#555")
    plt.tight_layout()
    return fig


def plot_xg_timeline(df: pd.DataFrame, entity_name: str, entity_type: str = "team"):
    """Plot cumulative xG vs actual goals over a season for a team or player."""
    col = entity_type  # 'team' or 'player'
    sub = df[df[col] == entity_name].sort_values(["match_id", "minute", "second"]).copy()

    if sub.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        style_dark(fig, ax)
        ax.text(0.5, 0.5, "No data available", ha="center", va="center",
                color=COLORS["text"], fontsize=14, transform=ax.transAxes)
        return fig

    sub = sub.reset_index(drop=True)
    sub["cum_xg"] = sub["statsbomb_xg"].cumsum()
    sub["cum_goals"] = sub["is_goal"].cumsum()
    sub["shot_num"] = range(1, len(sub) + 1)

    fig, ax = plt.subplots(figsize=(10, 5))
    style_dark(fig, ax)

    ax.plot(sub["shot_num"], sub["cum_xg"], color=COLORS["primary"],
            linewidth=2.5, label="Cumulative xG")
    ax.plot(sub["shot_num"], sub["cum_goals"], color=COLORS["goal"],
            linewidth=2.5, label="Actual Goals")
    ax.fill_between(
        sub["shot_num"], sub["cum_xg"], sub["cum_goals"],
        alpha=0.15,
        color=COLORS["goal"] if sub["cum_goals"].iloc[-1] > sub["cum_xg"].iloc[-1] else COLORS["saved"],
    )

    final_xg = sub["cum_xg"].iloc[-1]
    final_goals = sub["cum_goals"].iloc[-1]
    diff = final_goals - final_xg
    perf_label = f"{'Over' if diff > 0 else 'Under'}performing by {abs(diff):.1f} goals"

    ax.set_xlabel("Shot Number", color=COLORS["text"], fontsize=12)
    ax.set_ylabel("Goals / xG", color=COLORS["text"], fontsize=12)
    ax.set_title(
        f"{entity_name} — xG vs Actual Goals\n{perf_label}",
        color=COLORS["text"], fontsize=14, fontweight="bold",
    )
    ax.legend(
        fontsize=10, facecolor=COLORS["bg"],
        edgecolor="#555", labelcolor=COLORS["text"],
    )
    ax.tick_params(colors=COLORS["text"])
    for spine in ax.spines.values():
        spine.set_color("#555")
    plt.tight_layout()
    return fig


def plot_xg_scatter(df: pd.DataFrame, entity_name: str, entity_type: str = "team"):
    """Scatter plot of xG per shot vs outcome (goal/no goal)."""
    col = entity_type
    sub = df[df[col] == entity_name].copy()

    if sub.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        style_dark(fig, ax)
        ax.text(0.5, 0.5, "No data available", ha="center", va="center",
                color=COLORS["text"], fontsize=14, transform=ax.transAxes)
        return fig

    fig, ax = plt.subplots(figsize=(10, 5))
    style_dark(fig, ax)

    goals = sub[sub["is_goal"] == 1]
    misses = sub[sub["is_goal"] == 0]

    ax.scatter(
        range(len(misses)), misses["statsbomb_xg"],
        c=COLORS["saved"], alpha=0.5, s=40, label="No Goal", edgecolors="white", linewidth=0.3,
    )
    ax.scatter(
        range(len(misses), len(misses) + len(goals)), goals["statsbomb_xg"],
        c=COLORS["goal"], alpha=0.7, s=60, label="Goal", edgecolors="white", linewidth=0.3,
    )
    ax.axhline(y=sub["statsbomb_xg"].mean(), color=COLORS["primary"],
               linestyle="--", linewidth=1, alpha=0.7, label=f'Avg xG: {sub["statsbomb_xg"].mean():.3f}')

    ax.set_xlabel("Shot Index", color=COLORS["text"], fontsize=12)
    ax.set_ylabel("StatsBomb xG", color=COLORS["text"], fontsize=12)
    ax.set_title(
        f"{entity_name} — xG per Shot vs Outcome",
        color=COLORS["text"], fontsize=14, fontweight="bold",
    )
    ax.legend(
        fontsize=10, facecolor=COLORS["bg"],
        edgecolor="#555", labelcolor=COLORS["text"],
    )
    ax.tick_params(colors=COLORS["text"])
    for spine in ax.spines.values():
        spine.set_color("#555")
    plt.tight_layout()
    return fig


def plot_overperformers(df: pd.DataFrame, entity_type: str = "team", top_n: int = 15):
    """Bar chart of top over/under-performers (actual goals - xG)."""
    col = entity_type
    agg = df.groupby(col).agg(
        total_xg=("statsbomb_xg", "sum"),
        total_goals=("is_goal", "sum"),
        shots=("is_goal", "count"),
    ).reset_index()
    agg["diff"] = agg["total_goals"] - agg["total_xg"]
    agg = agg[agg["shots"] >= 20].sort_values("diff", ascending=True)

    # Take top and bottom
    bottom = agg.head(top_n // 2)
    top = agg.tail(top_n // 2)
    show = pd.concat([bottom, top])

    fig, ax = plt.subplots(figsize=(10, max(4, len(show) * 0.4)))
    style_dark(fig, ax)

    colors = [COLORS["goal"] if v > 0 else COLORS["saved"] for v in show["diff"]]
    ax.barh(range(len(show)), show["diff"], color=colors, edgecolor="white", linewidth=0.5)
    ax.set_yticks(range(len(show)))
    ax.set_yticklabels(show[col].values, color=COLORS["text"], fontsize=9)
    ax.axvline(x=0, color="white", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Goals - xG", color=COLORS["text"], fontsize=12)
    ax.set_title(
        f"Over/Under-Performers ({entity_type.title()}s)",
        color=COLORS["text"], fontsize=14, fontweight="bold",
    )
    ax.tick_params(colors=COLORS["text"])
    for spine in ax.spines.values():
        spine.set_color("#555")
    plt.tight_layout()
    return fig
