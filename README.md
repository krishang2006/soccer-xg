# Beyond xG — Shot Quality Model & Interactive Explorer

A complete soccer analytics project that builds an expected goals (xG) model from scratch using StatsBomb open data, compares it against StatsBomb's proprietary xG, and provides an interactive Streamlit app for exploration.

## What This Project Does

This project answers a core research question: **Can a model trained on contextual shot features match or outperform StatsBomb's pre-built xG?**

It trains three classifiers (Logistic Regression, Random Forest, XGBoost) on 10,000+ shot events engineered from raw StatsBomb event data, evaluates them against StatsBomb's built-in xG, and wraps everything in a four-page interactive Streamlit dashboard.

## Data

All data comes from [StatsBomb Open Data](https://github.com/statsbomb/open-data), loaded directly from JSON files on disk (no API calls).

**Competitions used:**
- FIFA World Cup 2018 & 2022
- UEFA Euro 2020 & 2024
- La Liga 2016/17 through 2020/21

**Dataset:** 10,160 shots from 402 matches, with 1,228 goals (12.1% conversion rate).

## How the xG Model Works

### Feature Engineering

Each shot is described by 17 features engineered from raw event data:

| Feature | Description |
|---------|-------------|
| `distance_to_goal` | Euclidean distance to goal center (120, 40) |
| `angle_to_goal` | Angle in degrees between shot location and the two goalposts |
| `is_header` | Whether the shot was a header |
| `is_other_body` | Body part other than foot or head |
| `under_pressure` | Shooter was under defensive pressure |
| `open_play` | Open play vs set piece/free kick |
| `preceding_pass` | Shot was preceded by a pass |
| `game_state` | Goal difference at time of shot |
| `minute` | Match minute |
| `x, y` | Raw shot coordinates on the pitch |
| `tech_*` | One-hot encoded technique (volley, half volley, lob, overhead kick, backheel, diving header) |

### Models

1. **Logistic Regression** — Linear baseline with standardized features
2. **Random Forest** — 300 trees, max depth 10
3. **XGBoost** — Tuned via 5-fold cross-validated grid search over learning rate, max depth, n_estimators, and subsample

## Key Findings

### Model Comparison (Test Set)

| Model | ROC-AUC | Log Loss | Brier Score |
|-------|---------|----------|-------------|
| **StatsBomb xG** | **0.8219** | **0.2794** | **0.0800** |
| Logistic Regression | 0.8070 | 0.2904 | 0.0840 |
| XGBoost | 0.8065 | 0.2905 | 0.0840 |
| Random Forest | 0.8013 | 0.2934 | 0.0847 |

### Interpretation

**StatsBomb's xG outperforms our models** across all three metrics. This is expected and instructive:

- StatsBomb's model uses **freeze-frame data** (positions of all defenders and the goalkeeper at the moment of the shot), which captures far more information than shot-level features alone.
- Our models rely only on shot location, body part, technique, pressure, and game context — features that are publicly available but incomplete.
- The gap (AUC 0.82 vs 0.81) is modest, meaning contextual features alone capture most of the signal, but the last few percentage points require spatial defensive context.

### Feature Importance

The XGBoost model reveals which features matter most for predicting goals:

- **Distance to goal** and **angle to goal** dominate — shot location is by far the strongest predictor.
- **Headers** have significantly lower conversion rates than foot shots.
- **Shot technique** (volleys, half volleys) captures shot difficulty.
- **Under pressure** and **game state** add modest but meaningful signal.

## How to Run

### Prerequisites

- Python 3.10+
- Git (to clone the StatsBomb data)

### Setup

```bash
# Clone this repo and enter the project directory
cd soccer_xg

# Clone the StatsBomb open data (if not already present)
git clone --depth 1 https://github.com/statsbomb/open-data.git ../statsbomb-data

# Install dependencies
pip install -r requirements.txt

# Train the models (takes ~1 minute)
python train_model.py

# Launch the app
streamlit run app.py
```

### App Pages

1. **Shot Quality Calculator** — Set shot parameters interactively and get predicted xG from the XGBoost model vs StatsBomb's average for similar locations.
2. **Shot Map Explorer** — Filter by competition, team, or player. View shots on a pitch, colored by outcome and sized by xG.
3. **Model Performance** — ROC curves, calibration diagrams, feature importance, and a comparison table across all models.
4. **xG vs Actual Goals** — Track cumulative xG vs actual goals for any team or player. Identify over- and under-performers.

## Project Structure

```
soccer_xg/
├── app.py                  # Streamlit app (4 pages)
├── data_loader.py          # StatsBomb JSON parsing
├── feature_engineering.py  # Feature computation
├── model.py                # Model training, evaluation, persistence
├── visualizations.py       # All matplotlib/mplsoccer plots
├── train_model.py          # Training pipeline script
├── requirements.txt        # Python dependencies
├── saved_models/           # Trained models and processed data (generated)
└── README.md
```

## Tech Stack

pandas, NumPy, scikit-learn, XGBoost, Streamlit, mplsoccer, matplotlib, seaborn

## License

This project uses data from [StatsBomb Open Data](https://github.com/statsbomb/open-data) under their open data license. The analysis code is provided as-is for educational purposes.
