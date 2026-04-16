"""Load and parse StatsBomb open-data JSON files from disk."""

import json
import os
from pathlib import Path

import pandas as pd

# Competitions and seasons to load
COMPETITIONS = [
    (43, 106, "FIFA World Cup", "2022"),
    (43, 3, "FIFA World Cup", "2018"),
    (55, 282, "UEFA Euro", "2024"),
    (55, 43, "UEFA Euro", "2020"),
    (11, 4, "La Liga", "2018/2019"),
    (11, 1, "La Liga", "2017/2018"),
    (11, 2, "La Liga", "2016/2017"),
    (11, 90, "La Liga", "2020/2021"),
    (11, 42, "La Liga", "2019/2020"),
]

DATA_DIR = Path(__file__).resolve().parent.parent / "statsbomb-data" / "data"


def load_matches(competition_id: int, season_id: int) -> list[dict]:
    """Load match metadata for a competition/season."""
    path = DATA_DIR / "matches" / str(competition_id) / f"{season_id}.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_events(match_id: int) -> list[dict]:
    """Load all events for a single match."""
    path = DATA_DIR / "events" / f"{match_id}.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def extract_shots_from_match(match_id: int, match_meta: dict) -> list[dict]:
    """Extract shot events from a single match, enriched with match context."""
    events = load_events(match_id)
    event_lookup = {e["id"]: e for e in events}

    # Build a running score timeline to compute game_state at each shot
    home_team = match_meta["home_team"]["home_team_name"]
    away_team = match_meta["away_team"]["away_team_name"]
    home_score = 0
    away_score = 0

    # Collect all goals in chronological order to track score
    goal_times = []
    for e in events:
        if e["type"]["name"] == "Shot" and e["shot"]["outcome"]["name"] == "Goal":
            goal_times.append(
                (e["minute"], e["second"], e["index"], e["team"]["name"])
            )
    goal_times.sort(key=lambda x: (x[0], x[1], x[2]))

    shots = []
    for event in events:
        if event["type"]["name"] != "Shot":
            continue

        shot_data = event["shot"]

        # Compute game state: score difference from shooter's perspective
        h, a = 0, 0
        for gmin, gsec, gidx, gteam in goal_times:
            if (gmin, gsec, gidx) < (event["minute"], event["second"], event["index"]):
                if gteam == home_team:
                    h += 1
                else:
                    a += 1
        shooter_team = event["team"]["name"]
        if shooter_team == home_team:
            game_state = h - a
        else:
            game_state = a - h

        # Check if preceded by a pass (look at related events)
        preceding_pass = False
        for rel_id in event.get("related_events", []):
            rel_event = event_lookup.get(rel_id)
            if rel_event and rel_event["type"]["name"] == "Pass":
                preceding_pass = True
                break

        # Body part normalization
        body_part_raw = shot_data["body_part"]["name"]
        if body_part_raw in ("Left Foot", "Right Foot"):
            body_part = "Foot"
        elif body_part_raw == "Head":
            body_part = "Head"
        else:
            body_part = "Other"

        # Shot type (open play vs set piece)
        shot_type = shot_data["type"]["name"]
        open_play = shot_type == "Open Play"

        # Outcome
        outcome = shot_data["outcome"]["name"]
        is_goal = 1 if outcome == "Goal" else 0

        shots.append(
            {
                "match_id": match_id,
                "competition": match_meta["competition"]["competition_name"],
                "season": match_meta["season"]["season_name"],
                "team": shooter_team,
                "player": event["player"]["name"],
                "minute": event["minute"],
                "second": event["second"],
                "x": event["location"][0],
                "y": event["location"][1],
                "body_part": body_part,
                "shot_technique": shot_data["technique"]["name"],
                "under_pressure": bool(event.get("under_pressure", False)),
                "open_play": open_play,
                "shot_type": shot_type,
                "preceding_pass": preceding_pass,
                "game_state": game_state,
                "outcome": outcome,
                "is_goal": is_goal,
                "statsbomb_xg": shot_data["statsbomb_xg"],
            }
        )

    return shots


def load_all_shots() -> pd.DataFrame:
    """Load all shot events across all configured competitions and seasons."""
    all_shots = []
    for comp_id, season_id, comp_name, season_name in COMPETITIONS:
        match_file = DATA_DIR / "matches" / str(comp_id) / f"{season_id}.json"
        if not match_file.exists():
            print(f"Skipping {comp_name} {season_name}: no match file")
            continue

        matches = load_matches(comp_id, season_id)
        for match in matches:
            mid = match["match_id"]
            event_file = DATA_DIR / "events" / f"{mid}.json"
            if not event_file.exists():
                continue
            try:
                shots = extract_shots_from_match(mid, match)
                all_shots.extend(shots)
            except Exception as e:
                print(f"Error processing match {mid}: {e}")

    df = pd.DataFrame(all_shots)
    print(f"Loaded {len(df)} shots from {df['match_id'].nunique()} matches")
    return df


if __name__ == "__main__":
    df = load_all_shots()
    print(df.head())
    print(f"\nGoal rate: {df['is_goal'].mean():.3f}")
    print(f"\nCompetitions:\n{df['competition'].value_counts()}")
