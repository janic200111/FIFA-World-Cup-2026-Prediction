import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from train_xgboost_scores import TARGET_COLUMNS, load_encoding, one_hot_column


MODEL_TEAM_ALIASES = {
    "USA": "United States",
    "Cabo Verde": "Cape Verde",
    "Côte d'Ivoire": "Ivory Coast",
}

GROUP_MATCH_COLUMNS = [
    "match_id",
    "group",
    "date_utc",
    "venue",
    "home_team",
    "away_team",
    "home_score",
    "away_score",
    "result",
    "simulations",
]

STANDINGS_COLUMNS = [
    "group",
    "position",
    "team",
    "played",
    "wins",
    "draws",
    "losses",
    "goals_for",
    "goals_against",
    "goal_difference",
    "points",
]

KNOCKOUT_COLUMNS = [
    "match_id",
    "round",
    "date_utc",
    "venue",
    "slot_home",
    "slot_away",
    "home_team",
    "away_team",
    "home_score",
    "away_score",
    "home_expected_goals",
    "away_expected_goals",
    "winner",
    "loser",
    "tie_breaker",
    "winner_rate",
    "simulations",
]

def load_models(model_dir: Path) -> dict[str, xgb.Booster]:
    models = {}
    for target in TARGET_COLUMNS:
        model = xgb.Booster()
        model.load_model(str(model_dir / f"xgb_{target}.json"))
        models[target] = model
    return models


def model_team_name(team: str) -> str:
    return MODEL_TEAM_ALIASES.get(team, team)


def prediction_key(home_team: str, away_team: str, date_utc: str) -> tuple[str, str, str]:
    return model_team_name(home_team), model_team_name(away_team), date_utc[:10]


def feature_index(encoding: dict) -> dict[str, int]:
    if "_feature_index" not in encoding:
        encoding["_feature_index"] = {
            column: index for index, column in enumerate(encoding["feature_columns"])
        }
    return encoding["_feature_index"]


def latest_features(encoding: dict, team: str) -> dict:
    return encoding.get("latest_team_features", {}).get(team, {})


def expected_from_elo(home_elo: float | None, away_elo: float | None, neutral: bool) -> tuple[float | None, float | None]:
    if home_elo is None or away_elo is None:
        return None, None
    home_adjustment = 0.0 if neutral else 100.0
    home_expected = 1.0 / (1.0 + 10.0 ** ((away_elo - (home_elo + home_adjustment)) / 400.0))
    return home_expected, 1.0 - home_expected


def prediction_matrix(
    encoding: dict,
    home_team: str,
    away_team: str,
    date_utc: str,
    neutral: bool = True,
) -> xgb.DMatrix:
    feature_columns = encoding["feature_columns"]
    index = feature_index(encoding)
    numeric_defaults = encoding.get("numeric_defaults", {})
    values = np.zeros(len(feature_columns), dtype=float)

    for column, default in numeric_defaults.items():
        if column in index:
            values[index[column]] = float(default)

    date = pd.to_datetime(date_utc[:10], errors="coerce")
    base_values = {
        "neutral": 1.0 if neutral else 0.0,
        "year": float(date.year),
        "month": float(date.month),
        "day": float(date.day),
        "day_of_week": float(date.dayofweek),
    }
    for column, value in base_values.items():
        if column in index:
            values[index[column]] = value

    home_features = latest_features(encoding, home_team)
    away_features = latest_features(encoding, away_team)
    numeric_values = {
        "home_elo_before": home_features.get("elo"),
        "away_elo_before": away_features.get("elo"),
        "home_avg_goals_last_5": home_features.get("avg_goals_last_5"),
        "away_avg_goals_last_5": away_features.get("avg_goals_last_5"),
        "home_avg_conceded_last_5": home_features.get("avg_conceded_last_5"),
        "away_avg_conceded_last_5": away_features.get("avg_conceded_last_5"),
        "home_winrate_last_10": home_features.get("winrate_last_10"),
        "away_winrate_last_10": away_features.get("winrate_last_10"),
    }
    home_elo_expected, away_elo_expected = expected_from_elo(
        numeric_values["home_elo_before"],
        numeric_values["away_elo_before"],
        neutral,
    )
    numeric_values["home_elo_expected"] = home_elo_expected
    numeric_values["away_elo_expected"] = away_elo_expected

    for column, value in numeric_values.items():
        if column in index and value is not None:
            values[index[column]] = float(value)

    for column, team in (("home_team", home_team), ("away_team", away_team)):
        encoded_column = one_hot_column(column, team)
        if encoded_column in index:
            values[index[encoded_column]] = 1.0

    return xgb.DMatrix(values.reshape(1, -1), feature_names=feature_columns)


def predict_expected_scores(
    models: dict[str, xgb.Booster],
    encoding: dict,
    home_team: str,
    away_team: str,
    date_utc: str,
    prediction_cache: dict | None = None,
) -> tuple[float, float, int, int]:
    cache_key = prediction_key(home_team, away_team, date_utc)
    if prediction_cache is not None and cache_key in prediction_cache:
        home_expected, away_expected = prediction_cache[cache_key]
        return home_expected, away_expected, max(0, round(home_expected)), max(0, round(away_expected))

    model_home_team = model_team_name(home_team)
    model_away_team = model_team_name(away_team)
    x = prediction_matrix(encoding, model_home_team, model_away_team, date_utc, neutral=True)

    raw_scores = {}
    for target, model in models.items():
        raw_scores[target] = float(model.predict(x)[0])

    home_expected = raw_scores["home_score"]
    away_expected = raw_scores["away_score"]
    if prediction_cache is not None:
        prediction_cache[cache_key] = (home_expected, away_expected)

    home_score = max(0, round(home_expected))
    away_score = max(0, round(away_expected))
    return home_expected, away_expected, home_score, away_score


def sample_poisson_scores(home_expected: float, away_expected: float, rng: np.random.Generator) -> tuple[int, int]:
    home_lambda = max(0.05, home_expected)
    away_lambda = max(0.05, away_expected)
    return int(rng.poisson(home_lambda)), int(rng.poisson(away_lambda))


def average_poisson_scores(
    home_expected: float,
    away_expected: float,
    simulations: int,
    rng: np.random.Generator,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    home_lambda = max(0.05, home_expected)
    away_lambda = max(0.05, away_expected)
    home_samples = rng.poisson(home_lambda, size=simulations)
    away_samples = rng.poisson(away_lambda, size=simulations)
    return (
        float(home_samples.mean()),
        float(away_samples.mean()),
        home_samples,
        away_samples,
    )


def result_label(home_score: int, away_score: int) -> str:
    if home_score > away_score:
        return "home_win"
    if home_score < away_score:
        return "away_win"
    return "draw"


def blank_stats() -> dict:
    return {
        "played": 0,
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "goals_for": 0,
        "goals_against": 0,
        "goal_difference": 0,
        "points": 0,
    }


def ranking_key(row: dict) -> tuple:
    return (
        -float(row["points"]),
        -float(row["goal_difference"]),
        -float(row["goals_for"]),
        str(row["team"]),
    )


def add_match_to_table(
    table: dict,
    group: str,
    home_team: str,
    away_team: str,
    home_score: int,
    away_score: int,
) -> None:
    home = table[group][home_team]
    away = table[group][away_team]

    home["played"] += 1
    away["played"] += 1
    home["goals_for"] += home_score
    home["goals_against"] += away_score
    away["goals_for"] += away_score
    away["goals_against"] += home_score

    if home_score > away_score:
        home["wins"] += 1
        home["points"] += 3
        away["losses"] += 1
    elif home_score < away_score:
        away["wins"] += 1
        away["points"] += 3
        home["losses"] += 1
    else:
        home["draws"] += 1
        away["draws"] += 1
        home["points"] += 1
        away["points"] += 1

    home["goal_difference"] = home["goals_for"] - home["goals_against"]
    away["goal_difference"] = away["goals_for"] - away["goals_against"]


def build_standings_rows(table: dict) -> list[dict]:
    rows = []
    for group in sorted(table):
        group_rows = []
        for team, stats in table[group].items():
            group_rows.append({"group": group, "team": team, **stats})
        group_rows.sort(key=ranking_key)

        for position, row in enumerate(group_rows, start=1):
            rows.append({"group": group, "position": position, **{k: v for k, v in row.items() if k != "group"}})
    return rows


def simulate_group_stage(
    fixtures: pd.DataFrame,
    models: dict,
    encoding: dict,
    rng: np.random.Generator,
    prediction_cache: dict,
) -> tuple[list[dict], list[dict]]:
    group_table = defaultdict(lambda: defaultdict(blank_stats))
    match_rows = []

    for fixture in fixtures.sort_values("match_id").to_dict("records"):
        home_expected, away_expected, _, _ = predict_expected_scores(
            models=models,
            encoding=encoding,
            home_team=fixture["home_team"],
            away_team=fixture["away_team"],
            date_utc=fixture["date_utc"],
            prediction_cache=prediction_cache,
        )
        home_score, away_score = sample_poisson_scores(home_expected, away_expected, rng)

        match_rows.append(
            {
                "match_id": fixture["match_id"],
                "group": fixture["group"],
                "date_utc": fixture["date_utc"],
                "venue": fixture["venue"],
                "home_team": fixture["home_team"],
                "away_team": fixture["away_team"],
                "home_score": home_score,
                "away_score": away_score,
                "result": result_label(home_score, away_score),
                "simulations": 1,
            }
        )

        add_match_to_table(
            table=group_table,
            group=fixture["group"],
            home_team=fixture["home_team"],
            away_team=fixture["away_team"],
            home_score=home_score,
            away_score=away_score,
        )

    return match_rows, build_standings_rows(group_table)


def simulate_group_stage_average(
    fixtures: pd.DataFrame,
    models: dict,
    encoding: dict,
    rng: np.random.Generator,
    prediction_cache: dict,
    simulations: int,
) -> tuple[list[dict], list[dict]]:
    group_table = defaultdict(lambda: defaultdict(blank_stats))
    match_rows = []

    for fixture in fixtures.sort_values("match_id").to_dict("records"):
        home_expected, away_expected, _, _ = predict_expected_scores(
            models=models,
            encoding=encoding,
            home_team=fixture["home_team"],
            away_team=fixture["away_team"],
            date_utc=fixture["date_utc"],
            prediction_cache=prediction_cache,
        )
        home_score, away_score, _, _ = average_poisson_scores(
            home_expected,
            away_expected,
            simulations,
            rng,
        )
        home_score = round(home_score, 3)
        away_score = round(away_score, 3)

        match_rows.append(
            {
                "match_id": fixture["match_id"],
                "group": fixture["group"],
                "date_utc": fixture["date_utc"],
                "venue": fixture["venue"],
                "home_team": fixture["home_team"],
                "away_team": fixture["away_team"],
                "home_score": home_score,
                "away_score": away_score,
                "result": result_label(home_score, away_score),
                "simulations": simulations,
            }
        )

        add_match_to_table(
            table=group_table,
            group=fixture["group"],
            home_team=fixture["home_team"],
            away_team=fixture["away_team"],
            home_score=home_score,
            away_score=away_score,
        )

    return match_rows, build_standings_rows(group_table)


def qualification_maps(standings: list[dict]) -> tuple[dict, list[dict]]:
    by_group = defaultdict(list)
    for row in standings:
        by_group[row["group"]].append(row)

    slots = {}
    third_place_rows = []
    for group, rows in by_group.items():
        rows = sorted(rows, key=lambda row: int(row["position"]))
        slots[f"Winner Group {group}"] = rows[0]["team"]
        slots[f"Runner-up Group {group}"] = rows[1]["team"]
        third_place_rows.append(rows[2])

    third_place_rows.sort(key=ranking_key)
    return slots, third_place_rows[:8]


def parse_best_third_groups(slot_name: str) -> list[str]:
    match = re.search(r"Groups ([A-L/]+)", slot_name)
    if not match:
        return []
    return match.group(1).split("/")


def build_best_third_assignments(knockout_slots: pd.DataFrame, best_thirds: list[dict]) -> dict[str, str]:
    best_third_slot_names = [
        slot
        for slot in list(knockout_slots["slot_home"]) + list(knockout_slots["slot_away"])
        if str(slot).startswith("Best 3rd")
    ]
    best_third_slot_names = list(dict.fromkeys(best_third_slot_names))
    candidates = {
        slot: [row for row in best_thirds if row["group"] in set(parse_best_third_groups(slot))]
        for slot in best_third_slot_names
    }

    ordered_slots = sorted(best_third_slot_names, key=lambda slot: len(candidates[slot]))

    def assign(slot_index: int, used_teams: set[str], current: dict[str, str]) -> dict[str, str] | None:
        if slot_index == len(ordered_slots):
            return current

        slot = ordered_slots[slot_index]
        for row in candidates[slot]:
            if row["team"] in used_teams:
                continue
            result = assign(
                slot_index + 1,
                used_teams | {row["team"]},
                {**current, slot: row["team"]},
            )
            if result is not None:
                return result
        return None

    assignments = assign(0, set(), {})
    if assignments is None:
        details = {slot: [row["team"] for row in rows] for slot, rows in candidates.items()}
        raise ValueError(f"Nie moge dopasowac slotow Best 3rd: {details}")
    return assignments


def resolve_slot(slot_name: str, slots: dict, best_third_assignments: dict[str, str], results: dict) -> str:
    if slot_name in slots:
        return slots[slot_name]

    match = re.match(r"(Winner|Loser) Match (\d+)", slot_name)
    if match:
        field = "winner" if match.group(1) == "Winner" else "loser"
        return results[int(match.group(2))][field]

    if slot_name.startswith("Best 3rd"):
        return best_third_assignments[slot_name]

    raise ValueError(f"Nieznany slot: {slot_name}")


def decide_knockout_winner(
    home_team: str,
    away_team: str,
    home_score: int,
    away_score: int,
    home_expected: float,
    away_expected: float,
) -> tuple[str, str, str]:
    if home_score > away_score:
        return home_team, away_team, ""
    if home_score < away_score:
        return away_team, home_team, ""
    if home_expected >= away_expected:
        return home_team, away_team, "expected_goals"
    return away_team, home_team, "expected_goals"


def winner_rate_from_samples(
    home_team: str,
    away_team: str,
    winner: str,
    home_samples: np.ndarray,
    away_samples: np.ndarray,
    home_expected: float,
    away_expected: float,
) -> float:
    home_wins = home_samples > away_samples
    away_wins = away_samples > home_samples
    draws = home_samples == away_samples

    if home_expected >= away_expected:
        home_wins = home_wins | draws
    else:
        away_wins = away_wins | draws

    if winner == home_team:
        return float(home_wins.mean())
    if winner == away_team:
        return float(away_wins.mean())
    return 0.0


def simulate_knockout(
    knockout_slots: pd.DataFrame,
    standings: list[dict],
    models: dict,
    encoding: dict,
    rng: np.random.Generator,
    prediction_cache: dict,
) -> list[dict]:
    slots, best_thirds = qualification_maps(standings)
    best_third_assignments = build_best_third_assignments(knockout_slots, best_thirds)
    results = {}
    rows = []

    for fixture in knockout_slots.sort_values("match_id").to_dict("records"):
        home_team = resolve_slot(fixture["slot_home"], slots, best_third_assignments, results)
        away_team = resolve_slot(fixture["slot_away"], slots, best_third_assignments, results)

        home_expected, away_expected, _, _ = predict_expected_scores(
            models=models,
            encoding=encoding,
            home_team=home_team,
            away_team=away_team,
            date_utc=fixture["date_utc"],
            prediction_cache=prediction_cache,
        )
        home_score, away_score = sample_poisson_scores(home_expected, away_expected, rng)
        winner, loser, tie_breaker = decide_knockout_winner(
            home_team=home_team,
            away_team=away_team,
            home_score=home_score,
            away_score=away_score,
            home_expected=home_expected,
            away_expected=away_expected,
        )

        row = {
            "match_id": int(fixture["match_id"]),
            "round": fixture["round"],
            "date_utc": fixture["date_utc"],
            "venue": fixture["venue"],
            "slot_home": fixture["slot_home"],
            "slot_away": fixture["slot_away"],
            "home_team": home_team,
            "away_team": away_team,
            "home_score": home_score,
            "away_score": away_score,
            "home_expected_goals": round(home_expected, 3),
            "away_expected_goals": round(away_expected, 3),
            "winner": winner,
            "loser": loser,
            "tie_breaker": tie_breaker,
            "winner_rate": 1.0,
            "simulations": 1,
        }
        rows.append(row)
        results[int(fixture["match_id"])] = row

    return rows


def simulate_knockout_average(
    knockout_slots: pd.DataFrame,
    standings: list[dict],
    models: dict,
    encoding: dict,
    rng: np.random.Generator,
    prediction_cache: dict,
    simulations: int,
) -> list[dict]:
    slots, best_thirds = qualification_maps(standings)
    best_third_assignments = build_best_third_assignments(knockout_slots, best_thirds)
    results = {}
    rows = []

    for fixture in knockout_slots.sort_values("match_id").to_dict("records"):
        home_team = resolve_slot(fixture["slot_home"], slots, best_third_assignments, results)
        away_team = resolve_slot(fixture["slot_away"], slots, best_third_assignments, results)

        home_expected, away_expected, _, _ = predict_expected_scores(
            models=models,
            encoding=encoding,
            home_team=home_team,
            away_team=away_team,
            date_utc=fixture["date_utc"],
            prediction_cache=prediction_cache,
        )
        home_score, away_score, home_samples, away_samples = average_poisson_scores(
            home_expected,
            away_expected,
            simulations,
            rng,
        )
        home_score = round(home_score, 3)
        away_score = round(away_score, 3)
        winner, loser, tie_breaker = decide_knockout_winner(
            home_team=home_team,
            away_team=away_team,
            home_score=home_score,
            away_score=away_score,
            home_expected=home_expected,
            away_expected=away_expected,
        )

        row = {
            "match_id": int(fixture["match_id"]),
            "round": fixture["round"],
            "date_utc": fixture["date_utc"],
            "venue": fixture["venue"],
            "slot_home": fixture["slot_home"],
            "slot_away": fixture["slot_away"],
            "home_team": home_team,
            "away_team": away_team,
            "home_score": home_score,
            "away_score": away_score,
            "home_expected_goals": round(home_expected, 3),
            "away_expected_goals": round(away_expected, 3),
            "winner": winner,
            "loser": loser,
            "tie_breaker": tie_breaker,
            "winner_rate": round(
                winner_rate_from_samples(
                    home_team,
                    away_team,
                    winner,
                    home_samples,
                    away_samples,
                    home_expected,
                    away_expected,
                ),
                4,
            ),
            "simulations": simulations,
        }
        rows.append(row)
        results[int(fixture["match_id"])] = row

    return rows


def qualified_teams_from_standings(standings: list[dict]) -> set[str]:
    slots, best_thirds = qualification_maps(standings)
    return set(slots.values()) | {row["team"] for row in best_thirds}


def simulate_once(
    group_fixtures: pd.DataFrame,
    knockout_slots: pd.DataFrame,
    models: dict,
    encoding: dict,
    rng: np.random.Generator,
    prediction_cache: dict,
) -> dict:
    group_matches, standings = simulate_group_stage(
        group_fixtures,
        models,
        encoding,
        rng,
        prediction_cache,
    )
    knockout_matches = simulate_knockout(
        knockout_slots,
        standings,
        models,
        encoding,
        rng,
        prediction_cache,
    )
    champion = next(row["winner"] for row in knockout_matches if int(row["match_id"]) == 104)
    return {
        "group_matches": group_matches,
        "standings": standings,
        "qualified_teams": qualified_teams_from_standings(standings),
        "knockout_matches": knockout_matches,
        "champion": champion,
    }


def average(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def aggregate_group_matches(simulations: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for simulation in simulations:
        for row in simulation["group_matches"]:
            grouped[int(row["match_id"])].append(row)

    rows = []
    for match_id in sorted(grouped):
        match_rows = grouped[match_id]
        template = match_rows[0]
        home_scores = [float(row["home_score"]) for row in match_rows]
        away_scores = [float(row["away_score"]) for row in match_rows]
        avg_home = average(home_scores)
        avg_away = average(away_scores)
        rows.append(
            {
                "match_id": match_id,
                "group": template["group"],
                "date_utc": template["date_utc"],
                "venue": template["venue"],
                "home_team": template["home_team"],
                "away_team": template["away_team"],
                "home_score": round(avg_home, 3),
                "away_score": round(avg_away, 3),
                "result": result_label(avg_home, avg_away),
                "simulations": len(match_rows),
            }
        )
    return rows


def aggregate_standings(simulations: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    winner_counts = Counter()
    qualification_counts = Counter()

    for simulation in simulations:
        for row in simulation["standings"]:
            grouped[(row["group"], row["team"])].append(row)
            if int(row["position"]) == 1:
                winner_counts[(row["group"], row["team"])] += 1
        for team in simulation["qualified_teams"]:
            qualification_counts[team] += 1

    rows = []
    total = len(simulations)
    for (group, team), team_rows in sorted(grouped.items()):
        rows.append(
            {
                "group": group,
                "avg_position": round(average([int(row["position"]) for row in team_rows]), 3),
                "team": team,
                "played": round(average([int(row["played"]) for row in team_rows]), 3),
                "wins": round(average([int(row["wins"]) for row in team_rows]), 3),
                "draws": round(average([int(row["draws"]) for row in team_rows]), 3),
                "losses": round(average([int(row["losses"]) for row in team_rows]), 3),
                "goals_for": round(average([int(row["goals_for"]) for row in team_rows]), 3),
                "goals_against": round(average([int(row["goals_against"]) for row in team_rows]), 3),
                "goal_difference": round(average([int(row["goal_difference"]) for row in team_rows]), 3),
                "points": round(average([int(row["points"]) for row in team_rows]), 3),
                "group_winner_rate": round(winner_counts[(group, team)] / total, 4),
                "qualification_rate": round(qualification_counts[team] / total, 4),
            }
        )

    rows.sort(key=lambda row: (row["group"], row["avg_position"], -row["points"], row["team"]))
    return rows


def aggregate_knockout_matches(simulations: list[dict]) -> list[dict]:
    by_match_id = defaultdict(list)
    for simulation in simulations:
        for row in simulation["knockout_matches"]:
            by_match_id[int(row["match_id"])].append(row)

    rows = []
    for match_id in sorted(by_match_id):
        match_rows = by_match_id[match_id]
        pair_counts = Counter((row["home_team"], row["away_team"]) for row in match_rows)
        home_team, away_team = pair_counts.most_common(1)[0][0]
        pair_rows = [row for row in match_rows if row["home_team"] == home_team and row["away_team"] == away_team]
        template = pair_rows[0]
        winner_counts = Counter(row["winner"] for row in pair_rows)
        home_avg = average([float(row["home_score"]) for row in pair_rows])
        away_avg = average([float(row["away_score"]) for row in pair_rows])
        home_xg = average([float(row["home_expected_goals"]) for row in pair_rows])
        away_xg = average([float(row["away_expected_goals"]) for row in pair_rows])
        if home_avg > away_avg:
            winner, loser, tie_breaker = home_team, away_team, ""
        elif home_avg < away_avg:
            winner, loser, tie_breaker = away_team, home_team, ""
        elif home_xg >= away_xg:
            winner, loser, tie_breaker = home_team, away_team, "average_expected_goals"
        else:
            winner, loser, tie_breaker = away_team, home_team, "average_expected_goals"
        winner_count = winner_counts[winner]

        rows.append(
            {
                "match_id": match_id,
                "round": template["round"],
                "date_utc": template["date_utc"],
                "venue": template["venue"],
                "slot_home": template["slot_home"],
                "slot_away": template["slot_away"],
                "home_team": home_team,
                "away_team": away_team,
                "home_score": round(home_avg, 3),
                "away_score": round(away_avg, 3),
                "home_expected_goals": round(home_xg, 3),
                "away_expected_goals": round(away_xg, 3),
                "winner": winner,
                "loser": loser,
                "tie_breaker": tie_breaker,
                "winner_rate": round(winner_count / len(pair_rows), 4),
                "simulations": len(pair_rows),
            }
        )
    return rows


def champion_rows(simulations: list[dict]) -> list[dict]:
    counts = Counter(simulation["champion"] for simulation in simulations)
    total = len(simulations)
    return [
        {"team": team, "titles": count, "title_rate": round(count / total, 4)}
        for team, count in counts.most_common()
    ]


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def mermaid_id(match_id: int) -> str:
    return f"M{match_id}"


def build_tree_markdown(knockout_rows: list[dict]) -> str:
    rows_by_id = {int(row["match_id"]): row for row in knockout_rows}
    champion = rows_by_id[104]["winner"]
    lines = [
        "# World Cup 2026 simulation tree",
        "",
        f"Champion from average match results: **{champion}**",
        "",
        "## Average-score knockout tree",
        "",
        "```mermaid",
        "flowchart LR",
    ]

    for row in knockout_rows:
        node = mermaid_id(int(row["match_id"]))
        label = (
            f"{row['round']} {row['match_id']}<br/>"
            f"{row['home_team']} {row['home_score']}-{row['away_score']} {row['away_team']}<br/>"
            f"Winner: {row['winner']} ({row['winner_rate']:.1%} MC win rate)"
        )
        lines.append(f'  {node}["{label}"]')

    for row in knockout_rows:
        match_id = int(row["match_id"])
        if match_id >= 89:
            for slot in (row["slot_home"], row["slot_away"]):
                previous = re.search(r"Match (\d+)", slot)
                if previous:
                    lines.append(f"  {mermaid_id(int(previous.group(1)))} --> {mermaid_id(match_id)}")

    lines.extend(["```", ""])

    for round_name in [
        "Round of 32",
        "Round of 16",
        "Quarter-final",
        "Semi-final",
        "Third-place playoff",
        "Final",
    ]:
        lines.append(f"## {round_name}")
        for row in [r for r in knockout_rows if r["round"] == round_name]:
            suffix = " by average expected goals" if row["tie_breaker"] else ""
            lines.append(
                f"- Match {row['match_id']}: {row['home_team']} {row['home_score']}-{row['away_score']} "
                f"{row['away_team']} -> {row['winner']} ({row['winner_rate']:.1%}){suffix}"
            )
        lines.append("")

    return "\n".join(lines)


def simulate(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_dir = Path(args.model_dir)
    encoding = load_encoding(model_dir / "encodings.json")
    models = load_models(model_dir)

    group_fixtures = pd.read_csv(args.group_fixtures)
    knockout_slots = pd.read_csv(args.knockout_slots)

    rng = np.random.default_rng(args.seed)
    prediction_cache = {}
    group_matches, standings = simulate_group_stage_average(
        fixtures=group_fixtures,
        models=models,
        encoding=encoding,
        rng=rng,
        prediction_cache=prediction_cache,
        simulations=args.simulations,
    )
    knockout_matches = simulate_knockout_average(
        knockout_slots=knockout_slots,
        standings=standings,
        models=models,
        encoding=encoding,
        rng=rng,
        prediction_cache=prediction_cache,
        simulations=args.simulations,
    )

    write_csv(output_dir / "group_match_results.csv", GROUP_MATCH_COLUMNS, group_matches)
    write_csv(output_dir / "group_standings.csv", STANDINGS_COLUMNS, standings)
    write_csv(output_dir / "knockout_match_results.csv", KNOCKOUT_COLUMNS, knockout_matches)

    with (output_dir / "knockout_tree.md").open("w", encoding="utf-8") as file:
        file.write(build_tree_markdown(knockout_matches))

    metadata = {
        "group_fixtures": args.group_fixtures,
        "knockout_slots": args.knockout_slots,
        "model_dir": args.model_dir,
        "simulations_per_match": args.simulations,
        "seed": args.seed,
        "team_aliases_for_model": MODEL_TEAM_ALIASES,
        "group_tie_breakers": ["points", "goal_difference", "goals_for", "team_name"],
        "score_sampling": "Poisson(lambda = XGBoost expected goals)",
        "approach": "for each scheduled match, sample n Poisson scorelines, use average goals to decide the match, then build tables/tree from those average match results",
        "knockout_draw_rule": "if average knockout goals are tied, winner is team with higher raw expected goals from model",
        "best_third_assignment": "backtracking assignment of best third-place teams matching slot group filters",
    }
    with (output_dir / "simulation_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    champion = next(row["winner"] for row in knockout_matches if int(row["match_id"]) == 104)
    print(f"Zapisano wyniki grup: {output_dir / 'group_match_results.csv'}")
    print(f"Zapisano tabele grup: {output_dir / 'group_standings.csv'}")
    print(f"Zapisano knockout: {output_dir / 'knockout_match_results.csv'}")
    print(f"Zapisano drabinke: {output_dir / 'knockout_tree.md'}")
    print(f"Zwyciezca mundialu po srednich wynikach meczow: {champion}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Symuluje caly FIFA World Cup 2026.")
    parser.add_argument("--group-fixtures", default="group_fixtures.csv")
    parser.add_argument("--knockout-slots", default="knockout_slots.csv")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--output-dir", default="simulation_outputs")
    parser.add_argument("--simulations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    simulate(parse_args())
