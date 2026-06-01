import argparse
import csv
from collections import defaultdict
from collections import deque
from pathlib import Path

import pandas as pd


DEFAULT_RATING = 1500.0
HOME_ADVANTAGE = 100.0
DEFAULT_K_FACTOR = 20.0
TOURNAMENT_K = {
    "FIFA World Cup": 60,
    "UEFA Euro": 50,
    "Copa América": 50,
    "FIFA World Cup qualification": 40,
    "UEFA Nations League": 30,
    "Friendly": 10,
}

ELO_COLUMNS = [
    "home_elo_before",
    "away_elo_before",
    "home_elo_after",
    "away_elo_after",
    "home_elo_expected",
    "away_elo_expected",
]

FORM_COLUMNS = [
    "home_avg_goals_last_5",
    "away_avg_goals_last_5",
    "home_avg_conceded_last_5",
    "away_avg_conceded_last_5",
    "home_winrate_last_10",
    "away_winrate_last_10",
]


def normalize_neutral(value) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def match_result(home_score: int, away_score: int) -> float:
    if home_score > away_score:
        return 1.0
    if home_score < away_score:
        return 0.0
    return 0.5


def expected_score(home_rating: float, away_rating: float, neutral: bool) -> float:
    home_adjustment = 0.0 if neutral else HOME_ADVANTAGE
    rating_diff = (away_rating - (home_rating + home_adjustment)) / 400.0
    return 1.0 / (1.0 + 10.0**rating_diff)


def k_factor_for_match(tournament: str, base_k: float) -> float:
    tournament = str(tournament)
    if tournament in TOURNAMENT_K:
        return float(TOURNAMENT_K[tournament])
    return base_k


def add_elo(df: pd.DataFrame, base_k: float, default_rating: float) -> pd.DataFrame:
    df = df.copy()
    df["_original_order"] = range(len(df))
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "home_team", "away_team", "home_score", "away_score"])
    df = df.sort_values(["date", "_original_order"]).reset_index(drop=True)

    ratings = defaultdict(lambda: float(default_rating))
    goals_for_history = defaultdict(lambda: deque(maxlen=5))
    goals_against_history = defaultdict(lambda: deque(maxlen=5))
    result_history = defaultdict(lambda: deque(maxlen=10))
    elo_values = []

    for row in df.to_dict("records"):
        home_team = row["home_team"]
        away_team = row["away_team"]
        home_goals = int(row["home_score"])
        away_goals = int(row["away_score"])
        home_before = ratings[home_team]
        away_before = ratings[away_team]
        neutral = normalize_neutral(row.get("neutral", False))
        home_expected = expected_score(home_before, away_before, neutral)
        away_expected = 1.0 - home_expected
        actual = match_result(home_goals, away_goals)
        k_factor = k_factor_for_match(row.get("tournament", ""), base_k)

        home_after = home_before + k_factor * (actual - home_expected)
        away_after = away_before + k_factor * ((1.0 - actual) - away_expected)
        ratings[home_team] = home_after
        ratings[away_team] = away_after

        home_goal_history = goals_for_history[home_team]
        away_goal_history = goals_for_history[away_team]
        home_conceded_history = goals_against_history[home_team]
        away_conceded_history = goals_against_history[away_team]
        home_result_history = result_history[home_team]
        away_result_history = result_history[away_team]

        elo_values.append(
            {
                "home_elo_before": round(home_before, 2),
                "away_elo_before": round(away_before, 2),
                "home_elo_after": round(home_after, 2),
                "away_elo_after": round(away_after, 2),
                "home_elo_expected": round(home_expected, 4),
                "away_elo_expected": round(away_expected, 4),
                "home_avg_goals_last_5": round(sum(home_goal_history) / len(home_goal_history), 3)
                if home_goal_history
                else 0.0,
                "away_avg_goals_last_5": round(sum(away_goal_history) / len(away_goal_history), 3)
                if away_goal_history
                else 0.0,
                "home_avg_conceded_last_5": round(sum(home_conceded_history) / len(home_conceded_history), 3)
                if home_conceded_history
                else 0.0,
                "away_avg_conceded_last_5": round(sum(away_conceded_history) / len(away_conceded_history), 3)
                if away_conceded_history
                else 0.0,
                "home_winrate_last_10": round(sum(home_result_history) / len(home_result_history), 3)
                if home_result_history
                else 0.0,
                "away_winrate_last_10": round(sum(away_result_history) / len(away_result_history), 3)
                if away_result_history
                else 0.0,
            }
        )

        home_goal_history.append(home_goals)
        away_goal_history.append(away_goals)
        home_conceded_history.append(away_goals)
        away_conceded_history.append(home_goals)
        home_result_history.append(actual)
        away_result_history.append(1.0 - actual)

    elo_df = pd.DataFrame(elo_values)
    df = pd.concat([df, elo_df], axis=1)
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    df = df.sort_values("_original_order").drop(columns=["_original_order"])
    return df


def save_latest_ratings(df: pd.DataFrame, output_path: Path) -> None:
    latest = {}
    for row in df.sort_values("date").to_dict("records"):
        latest[row["home_team"]] = row["home_elo_after"]
        latest[row["away_team"]] = row["away_elo_after"]

    rows = [{"team": team, "elo": rating} for team, rating in sorted(latest.items(), key=lambda item: -item[1])]
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["team", "elo"])
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dodaje historyczne rankingi Elo do results.csv.")
    parser.add_argument("--input", default="results.csv")
    parser.add_argument("--output", default="results_with_elo.csv")
    parser.add_argument("--ratings-output", default="elo_latest_ratings.csv")
    parser.add_argument("--base-k", type=float, default=DEFAULT_K_FACTOR)
    parser.add_argument("--default-rating", type=float, default=DEFAULT_RATING)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    ratings_output_path = Path(args.ratings_output)

    df = pd.read_csv(input_path)
    enriched = add_elo(df, base_k=args.base_k, default_rating=args.default_rating)
    enriched.to_csv(output_path, index=False, encoding="utf-8")
    save_latest_ratings(enriched, ratings_output_path)

    print(f"Zapisano wyniki z Elo: {output_path}")
    print(f"Zapisano aktualny ranking Elo: {ratings_output_path}")


if __name__ == "__main__":
    main()
