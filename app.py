"""Beyond xG — Interactive Streamlit App for Shot Quality Analysis."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import load_artifacts, MODEL_DIR
from feature_engineering import (
    compute_distance_to_goal,
    compute_angle_to_goal,
    get_feature_columns,
)
from visualizations import (
    plot_shot_map,
    plot_single_shot,
    plot_roc_curves,
    plot_calibration_curves,
    plot_feature_importance,
    plot_xg_timeline,
    plot_xg_scatter,
    plot_overperformers,
    COLORS,
)

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Beyond xG",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark theme CSS
st.markdown(
    """
    <style>
    .block-container { padding-top: 1rem; }
    .metric-card {
        background: #16213e;
        border-radius: 10px;
        padding: 15px 20px;
        text-align: center;
        border: 1px solid #333;
    }
    .metric-val { font-size: 28px; font-weight: bold; color: #3498db; }
    .metric-label { font-size: 13px; color: #aaa; margin-top: 4px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Load artifacts ───────────────────────────────────────────
@st.cache_resource
def get_artifacts():
    if not (MODEL_DIR / "xgb_model.pkl").exists():
        st.error("Models not found. Run `python train_model.py` first.")
        st.stop()
    return load_artifacts()


artifacts = get_artifacts()
xgb_model = artifacts["xgb_model"]
rf_model = artifacts["rf_model"]
lr_model = artifacts["lr_model"]
lr_scaler = artifacts["lr_scaler"]
feature_cols = artifacts["feature_cols"]
metrics = artifacts["metrics"]
shots_df = artifacts["shots_df"]


# ── Sidebar ──────────────────────────────────────────────────
st.sidebar.title("⚽ Beyond xG")
st.sidebar.markdown("Shot Quality Model & Explorer")
page = st.sidebar.radio(
    "Navigate",
    [
        "🎯 Shot Quality Calculator",
        "🗺️ Shot Map Explorer",
        "📊 Model Performance",
        "📈 xG vs Actual Goals",
    ],
)
st.sidebar.markdown("---")
st.sidebar.caption(
    "Data: StatsBomb Open Data  \n"
    "Model: XGBoost with contextual features"
)


# ── Helper: build feature vector for prediction ─────────────
def build_feature_vector(
    x, y, body_part, technique, under_pressure, open_play, preceding_pass, game_state, minute
):
    """Build a single-row DataFrame matching feature_cols for prediction."""
    dist = float(compute_distance_to_goal(pd.Series([x]), pd.Series([y])).iloc[0])
    angle = float(compute_angle_to_goal(pd.Series([x]), pd.Series([y])).iloc[0])

    row = {
        "distance_to_goal": dist,
        "angle_to_goal": angle,
        "is_header": 1 if body_part == "Head" else 0,
        "is_other_body": 1 if body_part == "Other" else 0,
        "under_pressure": int(under_pressure),
        "open_play": int(open_play),
        "preceding_pass": int(preceding_pass),
        "game_state": game_state,
        "minute": minute,
        "x": x,
        "y": y,
    }
    # Technique dummies
    for col in feature_cols:
        if col.startswith("tech_"):
            tech_name = col.replace("tech_", "")
            row[col] = 1 if technique == tech_name else 0

    return pd.DataFrame([row])[feature_cols]


# ═══════════════════════════════════════════════════════════════
# PAGE 1: Shot Quality Calculator
# ═══════════════════════════════════════════════════════════════
if page == "🎯 Shot Quality Calculator":
    st.title("🎯 Shot Quality Calculator")
    st.markdown("Set shot parameters and see the predicted goal probability from our XGBoost model vs StatsBomb's xG.")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Shot Parameters")
        x = st.slider("X position (0=own goal, 120=opponent goal)", 60.0, 120.0, 105.0, 0.5)
        y = st.slider("Y position (0=right touchline, 80=left touchline)", 0.0, 80.0, 40.0, 0.5)
        body_part = st.selectbox("Body Part", ["Foot", "Head", "Other"])

        # Available techniques from training data
        all_techniques = ["Normal", "Half Volley", "Volley", "Lob", "Overhead Kick", "Backheel", "Diving Header"]
        technique = st.selectbox("Technique", all_techniques)

        pressure = st.checkbox("Under Pressure")
        is_open_play = st.checkbox("Open Play", value=True)
        has_pass = st.checkbox("Preceded by Pass", value=True)
        game_state = st.slider("Game State (goal diff)", -3, 3, 0, 1,
                                help="Positive = winning, Negative = losing")
        minute = st.slider("Minute", 0, 90, 30)

    with col2:
        # Predict
        X_pred = build_feature_vector(x, y, body_part, technique, pressure, is_open_play, has_pass, game_state, minute)
        xg_pred = float(xgb_model.predict_proba(X_pred.values)[:, 1][0])

        # Get approximate StatsBomb xG from similar shots (nearest by location)
        dists = np.sqrt((shots_df["x"] - x) ** 2 + (shots_df["y"] - y) ** 2)
        nearest = shots_df.loc[dists.nsmallest(50).index]
        sbxg_approx = nearest["statsbomb_xg"].mean()

        # Metrics display
        st.subheader("Predicted Goal Probability")
        m1, m2 = st.columns(2)
        m1.metric("Our XGBoost Model", f"{xg_pred:.1%}")
        m2.metric("StatsBomb xG (approx)", f"{sbxg_approx:.1%}")

        diff = xg_pred - sbxg_approx
        if abs(diff) > 0.01:
            direction = "higher" if diff > 0 else "lower"
            st.info(f"Our model rates this shot **{abs(diff):.1%} {direction}** than StatsBomb's average for similar locations.")

        fig = plot_single_shot(x, y, xg_pred, sbxg_approx, body_part)
        st.pyplot(fig)
        plt.close(fig)

# ═══════════════════════════════════════════════════════════════
# PAGE 2: Shot Map Explorer
# ═══════════════════════════════════════════════════════════════
elif page == "🗺️ Shot Map Explorer":
    st.title("🗺️ Shot Map Explorer")

    col1, col2, col3 = st.columns(3)
    with col1:
        competitions = ["All"] + sorted(shots_df["competition"].unique().tolist())
        comp_filter = st.selectbox("Competition", competitions)
    with col2:
        if comp_filter != "All":
            teams = ["All"] + sorted(shots_df[shots_df["competition"] == comp_filter]["team"].unique().tolist())
        else:
            teams = ["All"] + sorted(shots_df["team"].unique().tolist())
        team_filter = st.selectbox("Team", teams)
    with col3:
        if team_filter != "All":
            players = ["All"] + sorted(shots_df[shots_df["team"] == team_filter]["player"].unique().tolist())
        elif comp_filter != "All":
            players = ["All"] + sorted(shots_df[shots_df["competition"] == comp_filter]["player"].unique().tolist())
        else:
            players = ["All"] + sorted(shots_df["player"].unique().tolist())
        player_filter = st.selectbox("Player", players)

    # Apply filters
    filtered = shots_df.copy()
    if comp_filter != "All":
        filtered = filtered[filtered["competition"] == comp_filter]
    if team_filter != "All":
        filtered = filtered[filtered["team"] == team_filter]
    if player_filter != "All":
        filtered = filtered[filtered["player"] == player_filter]

    if filtered.empty:
        st.warning("No shots match the selected filters.")
    else:
        # Summary stats
        st.markdown("### Summary")
        c1, c2, c3, c4, c5 = st.columns(5)
        total_shots = len(filtered)
        total_goals = filtered["is_goal"].sum()
        total_xg = filtered["statsbomb_xg"].sum()
        conv_rate = filtered["is_goal"].mean()
        xg_diff = total_goals - total_xg

        c1.metric("Shots", f"{total_shots}")
        c2.metric("Goals", f"{total_goals}")
        c3.metric("Total xG", f"{total_xg:.1f}")
        c4.metric("Conversion", f"{conv_rate:.1%}")
        c5.metric("Goals − xG", f"{xg_diff:+.1f}")

        # Shot map
        title_parts = []
        if player_filter != "All":
            title_parts.append(player_filter)
        elif team_filter != "All":
            title_parts.append(team_filter)
        if comp_filter != "All":
            title_parts.append(comp_filter)
        title = " — ".join(title_parts) if title_parts else "All Shots"

        fig = plot_shot_map(filtered, title=title)
        st.pyplot(fig)
        plt.close(fig)

# ═══════════════════════════════════════════════════════════════
# PAGE 3: Model Performance
# ═══════════════════════════════════════════════════════════════
elif page == "📊 Model Performance":
    st.title("📊 Model Performance")

    # Comparison table
    st.subheader("Model Comparison")
    comparison = pd.DataFrame(
        {
            "Model": list(metrics.keys()),
            "ROC-AUC": [m["auc"] for m in metrics.values()],
            "Log Loss": [m["log_loss"] for m in metrics.values()],
            "Brier Score": [m["brier_score"] for m in metrics.values()],
        }
    )
    comparison = comparison.sort_values("ROC-AUC", ascending=False).reset_index(drop=True)

    # Highlight best values
    st.dataframe(
        comparison.style.format({"ROC-AUC": "{:.4f}", "Log Loss": "{:.4f}", "Brier Score": "{:.4f}"}),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("**Lower** is better for Log Loss and Brier Score. **Higher** is better for ROC-AUC.")

    # Plots
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("ROC Curves")
        fig = plot_roc_curves(metrics)
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.subheader("Calibration Curves")
        fig = plot_calibration_curves(metrics)
        st.pyplot(fig)
        plt.close(fig)

    # Feature importance
    st.subheader("Feature Importance")
    tab1, tab2 = st.tabs(["XGBoost", "Random Forest"])
    with tab1:
        fig = plot_feature_importance(xgb_model, feature_cols, "XGBoost")
        st.pyplot(fig)
        plt.close(fig)
    with tab2:
        fig = plot_feature_importance(rf_model, feature_cols, "Random Forest")
        st.pyplot(fig)
        plt.close(fig)

# ═══════════════════════════════════════════════════════════════
# PAGE 4: xG vs Actual Goals
# ═══════════════════════════════════════════════════════════════
elif page == "📈 xG vs Actual Goals":
    st.title("📈 xG vs Actual Goals")

    analysis_type = st.radio("Analyze by", ["Team", "Player"], horizontal=True)
    entity_type = analysis_type.lower()

    col1, col2 = st.columns([1, 2])
    with col1:
        comp_filter = st.selectbox(
            "Competition",
            ["All"] + sorted(shots_df["competition"].unique().tolist()),
            key="xg_comp",
        )
        sub = shots_df if comp_filter == "All" else shots_df[shots_df["competition"] == comp_filter]

        entities = sorted(sub[entity_type].unique().tolist())
        # Default to an entity with enough shots
        entity_shots = sub.groupby(entity_type).size()
        default_entities = entity_shots[entity_shots >= 20].index.tolist()
        default = default_entities[0] if default_entities else entities[0]
        entity = st.selectbox(
            f"Select {analysis_type}",
            entities,
            index=entities.index(default) if default in entities else 0,
            key="xg_entity",
        )

    with col2:
        entity_data = sub[sub[entity_type] == entity]
        if not entity_data.empty:
            total_shots = len(entity_data)
            total_goals = entity_data["is_goal"].sum()
            total_xg = entity_data["statsbomb_xg"].sum()
            diff = total_goals - total_xg

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Shots", f"{total_shots}")
            m2.metric("Goals", f"{total_goals}")
            m3.metric("xG", f"{total_xg:.1f}")
            m4.metric("Goals − xG", f"{diff:+.1f}")

    # Timeline
    st.subheader("Cumulative xG vs Goals")
    fig = plot_xg_timeline(sub, entity, entity_type)
    st.pyplot(fig)
    plt.close(fig)

    # Scatter
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("xG per Shot vs Outcome")
        fig = plot_xg_scatter(sub, entity, entity_type)
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.subheader(f"Top Over/Under-Performers ({analysis_type}s)")
        fig = plot_overperformers(sub, entity_type, top_n=16)
        st.pyplot(fig)
        plt.close(fig)
