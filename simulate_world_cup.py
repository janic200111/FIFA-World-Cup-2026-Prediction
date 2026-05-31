import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
import xgboost as xgb

from train_xgboost_scores import TARGET_COLUMNS, load_encoding, prepare_prediction_row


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


def predict_expected_scores(
    models: dict[str, xgb.Booster],
    encoding: dict,
    home_team: str,
    away_team: str,
    date_utc: str,
) -> tuple[float, float, int, int]:
    x = prepare_prediction_row(
        home_team=model_team_name(home_team),
        away_team=model_team_name(away_team),
        date=date_utc[:10],
        neutral=True,
        encoding=encoding,
    )

    raw_scores = {}
    for target, model in models.items():
        raw_scores[target] = float(model.predict(xgb.DMatrix(x))[0])

    home_expected = raw_scores["home_score"]
    away_expected = raw_scores["away_score"]
    home_score = max(0, round(home_expected))
    away_score = max(0, round(away_expected))
    return home_expected, away_expected, home_score, away_score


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
        -int(row["points"]),
        -int(row["goal_difference"]),
        -int(row["goals_for"]),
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


def simulate_group_stage(fixtures: pd.DataFrame, models: dict, encoding: dict) -> tuple[list[dict], list[dict]]:
    group_table = defaultdict(lambda: defaultdict(blank_stats))
    match_rows = []

    for fixture in fixtures.sort_values("match_id").to_dict("records"):
        _, _, home_score, away_score = predict_expected_scores(
            models=models,
            encoding=encoding,
            home_team=fixture["home_team"],
            away_team=fixture["away_team"],
            date_utc=fixture["date_utc"],
        )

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


def resolve_slot(slot_name: str, slots: dict, best_thirds: list[dict], used_best_thirds: set[str], results: dict) -> str:
    if slot_name in slots:
        return slots[slot_name]

    match = re.match(r"(Winner|Loser) Match (\d+)", slot_name)
    if match:
        field = "winner" if match.group(1) == "Winner" else "loser"
        return results[int(match.group(2))][field]

    if slot_name.startswith("Best 3rd"):
        allowed_groups = set(parse_best_third_groups(slot_name))
        for row in best_thirds:
            if row["group"] in allowed_groups and row["team"] not in used_best_thirds:
                used_best_thirds.add(row["team"])
                return row["team"]
        raise ValueError(f"Nie moge dopasowac slotu: {slot_name}")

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


def simulate_knockout(
    knockout_slots: pd.DataFrame,
    standings: list[dict],
    models: dict,
    encoding: dict,
) -> list[dict]:
    slots, best_thirds = qualification_maps(standings)
    used_best_thirds = set()
    results = {}
    rows = []

    for fixture in knockout_slots.sort_values("match_id").to_dict("records"):
        home_team = resolve_slot(fixture["slot_home"], slots, best_thirds, used_best_thirds, results)
        away_team = resolve_slot(fixture["slot_away"], slots, best_thirds, used_best_thirds, results)

        home_expected, away_expected, home_score, away_score = predict_expected_scores(
            models=models,
            encoding=encoding,
            home_team=home_team,
            away_team=away_team,
            date_utc=fixture["date_utc"],
        )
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
        }
        rows.append(row)
        results[int(fixture["match_id"])] = row

    return rows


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
        f"Champion: **{champion}**",
        "",
        "```mermaid",
        "flowchart LR",
    ]

    for row in knockout_rows:
        node = mermaid_id(int(row["match_id"]))
        label = (
            f"{row['round']} {row['match_id']}<br/>"
            f"{row['home_team']} {row['home_score']}-{row['away_score']} {row['away_team']}<br/>"
            f"Winner: {row['winner']}"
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
            suffix = " after expected goals tie-break" if row["tie_breaker"] else ""
            lines.append(
                f"- Match {row['match_id']}: {row['home_team']} {row['home_score']}-{row['away_score']} "
                f"{row['away_team']} -> {row['winner']}{suffix}"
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

    group_matches, standings = simulate_group_stage(group_fixtures, models, encoding)
    knockout_matches = simulate_knockout(knockout_slots, standings, models, encoding)

    write_csv(output_dir / "group_match_results.csv", GROUP_MATCH_COLUMNS, group_matches)
    write_csv(output_dir / "group_standings.csv", STANDINGS_COLUMNS, standings)
    write_csv(output_dir / "knockout_match_results.csv", KNOCKOUT_COLUMNS, knockout_matches)

    with (output_dir / "knockout_tree.md").open("w", encoding="utf-8") as file:
        file.write(build_tree_markdown(knockout_matches))

    metadata = {
        "group_fixtures": args.group_fixtures,
        "knockout_slots": args.knockout_slots,
        "model_dir": args.model_dir,
        "team_aliases_for_model": MODEL_TEAM_ALIASES,
        "group_tie_breakers": ["points", "goal_difference", "goals_for", "team_name"],
        "knockout_draw_rule": "winner is team with higher raw expected goals from model",
        "best_third_assignment": "highest ranked available third-place team matching slot group filter",
    }
    with (output_dir / "simulation_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    champion = next(row["winner"] for row in knockout_matches if int(row["match_id"]) == 104)
    print(f"Zapisano wyniki grup: {output_dir / 'group_match_results.csv'}")
    print(f"Zapisano tabele grup: {output_dir / 'group_standings.csv'}")
    print(f"Zapisano knockout: {output_dir / 'knockout_match_results.csv'}")
    print(f"Zapisano drabinke: {output_dir / 'knockout_tree.md'}")
    print(f"Zwyciezca mundialu: {champion}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Symuluje caly FIFA World Cup 2026.")
    parser.add_argument("--group-fixtures", default="group_fixtures.csv")
    parser.add_argument("--knockout-slots", default="knockout_slots.csv")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--output-dir", default="simulation_outputs")
    return parser.parse_args()


if __name__ == "__main__":
    simulate(parse_args())
