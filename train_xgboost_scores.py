import argparse
import json
import math
from pathlib import Path

import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor


DROP_COLUMNS = ["tournament", "city", "country"]
TARGET_COLUMNS = ["home_score", "away_score"]
CATEGORICAL_COLUMNS = ["home_team", "away_team"]
DATE_COLUMN = "date"
NEUTRAL_COLUMN = "neutral"
MIN_TRAIN_DATE = "2000-01-01"
NUMERIC_FEATURE_CANDIDATES = [
    "home_elo_before",
    "away_elo_before",
    "home_elo_expected",
    "away_elo_expected",
    "home_avg_goals_last_5",
    "away_avg_goals_last_5",
    "home_avg_conceded_last_5",
    "away_avg_conceded_last_5",
    "home_winrate_last_10",
    "away_winrate_last_10",
]


def one_hot_column(column: str, value: str) -> str:
    safe_value = (
        str(value)
        .replace("\\", "_")
        .replace("/", "_")
        .replace(" ", "_")
        .replace(",", "")
    )
    return f"{column}__{safe_value}"


def latest_team_features(df: pd.DataFrame) -> dict:
    features = {}
    for row in df.sort_values(DATE_COLUMN).to_dict("records"):
        home_team = row["home_team"]
        away_team = row["away_team"]

        if "home_elo_after" in row and pd.notna(row["home_elo_after"]):
            features.setdefault(home_team, {})["elo"] = float(row["home_elo_after"])
        if "away_elo_after" in row and pd.notna(row["away_elo_after"]):
            features.setdefault(away_team, {})["elo"] = float(row["away_elo_after"])

        for prefix, team in (("home", home_team), ("away", away_team)):
            team_features = features.setdefault(team, {})
            for suffix in ("avg_goals_last_5", "avg_conceded_last_5", "winrate_last_10"):
                column = f"{prefix}_{suffix}"
                if column in row and pd.notna(row[column]):
                    team_features[suffix] = float(row[column])

    return features


def build_encoders(df: pd.DataFrame) -> dict:
    team_values = sorted(
        set(df["home_team"].dropna().astype(str)) | set(df["away_team"].dropna().astype(str))
    )
    numeric_columns = [column for column in NUMERIC_FEATURE_CANDIDATES if column in df.columns]
    one_hot_columns = [
        one_hot_column(column, value)
        for column in CATEGORICAL_COLUMNS
        for value in team_values
    ]
    base_feature_columns = [
        "neutral",
        "year",
        "month",
        "day",
        "day_of_week",
    ]

    return {
        "encoding_type": "one_hot",
        "team_categories": team_values,
        "unknown_value": -1,
        "drop_columns": DROP_COLUMNS,
        "target_columns": TARGET_COLUMNS,
        "numeric_columns": numeric_columns,
        "numeric_defaults": {
            column: float(df[column].mean()) if column in df.columns and df[column].notna().any() else 0.0
            for column in numeric_columns
        },
        "latest_team_features": latest_team_features(df),
        "feature_columns": base_feature_columns + numeric_columns + one_hot_columns,
    }


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    dates = pd.to_datetime(result[DATE_COLUMN], errors="coerce")
    result["year"] = dates.dt.year
    result["month"] = dates.dt.month
    result["day"] = dates.dt.day
    result["day_of_week"] = dates.dt.dayofweek
    result = result.drop(columns=[DATE_COLUMN])
    return result


def normalize_neutral_column(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    if NEUTRAL_COLUMN not in result.columns:
        result[NEUTRAL_COLUMN] = 0
        return result

    if result[NEUTRAL_COLUMN].dtype == bool:
        result[NEUTRAL_COLUMN] = result[NEUTRAL_COLUMN].astype(int)
    else:
        result[NEUTRAL_COLUMN] = (
            result[NEUTRAL_COLUMN]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({"true": 1, "false": 0, "1": 1, "0": 0, "yes": 1, "no": 0})
            .fillna(0)
            .astype(int)
        )
    return result


def encode_features(df: pd.DataFrame, encoding: dict) -> pd.DataFrame:
    result = df.copy()

    for column, default_value in encoding.get("numeric_defaults", {}).items():
        if column not in result.columns:
            result[column] = default_value
        result[column] = pd.to_numeric(result[column], errors="coerce").fillna(default_value)

    one_hot_data = {}
    for column in CATEGORICAL_COLUMNS:
        values = result[column].astype(str)
        for team in encoding["team_categories"]:
            one_hot_data[one_hot_column(column, team)] = (values == team).astype(int)

    if one_hot_data:
        result = pd.concat([result, pd.DataFrame(one_hot_data, index=result.index)], axis=1)

    return result[encoding["feature_columns"]].fillna(0)


def prepare_training_data(csv_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    df = pd.read_csv(csv_path)
    df = df.drop(columns=DROP_COLUMNS, errors="ignore")
    df = df.dropna(subset=TARGET_COLUMNS + CATEGORICAL_COLUMNS + [DATE_COLUMN])
    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    df = df.dropna(subset=[DATE_COLUMN]).sort_values(DATE_COLUMN).reset_index(drop=True)
    df = df[df[DATE_COLUMN] >= pd.Timestamp(MIN_TRAIN_DATE)].reset_index(drop=True)

    encoding = build_encoders(df)
    features = add_date_features(df.drop(columns=TARGET_COLUMNS))
    features = normalize_neutral_column(features)
    x = encode_features(features, encoding)
    y = df[TARGET_COLUMNS].astype(float)
    split_metadata = df[[DATE_COLUMN, "home_team", "away_team"]].copy()
    return x, y, split_metadata, encoding


def per_team_chronological_train_test_split(
    x: pd.DataFrame,
    y: pd.DataFrame,
    split_metadata: pd.DataFrame,
    test_size: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not 0 < test_size < 1:
        raise ValueError("--test-size musi byc liczba z zakresu (0, 1)")

    test_indices = set()
    teams = sorted(set(split_metadata["home_team"]) | set(split_metadata["away_team"]))
    for team in teams:
        team_matches = split_metadata[
            (split_metadata["home_team"] == team) | (split_metadata["away_team"] == team)
        ].sort_values(DATE_COLUMN)

        if len(team_matches) < 2:
            continue

        team_test_count = max(1, math.ceil(len(team_matches) * test_size))
        team_test_count = min(team_test_count, len(team_matches) - 1)
        test_indices.update(team_matches.tail(team_test_count).index.tolist())

    train_indices = [idx for idx in x.index if idx not in test_indices]
    test_indices = sorted(test_indices)

    if not train_indices or not test_indices:
        raise ValueError("--test-size daje pusty zbior treningowy albo testowy")

    return x.loc[train_indices], x.loc[test_indices], y.loc[train_indices], y.loc[test_indices]


def make_model() -> XGBRegressor:
    return XGBRegressor(
        objective="reg:squarederror",
        n_estimators=500,
        max_depth=4,
        learning_rate=0.03,
        subsample=1.0,
        colsample_bytree=1.0,
        n_jobs=-1,
    )


def train(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    x, y, split_metadata, encoding = prepare_training_data(Path(args.csv))
    x_train, x_test, y_train, y_test = per_team_chronological_train_test_split(
        x,
        y,
        split_metadata,
        test_size=args.test_size,
    )

    print(
        "Podzial per reprezentacja: "
        f"train={len(x_train)}, test={len(x_test)}, test_size={len(x_test) / len(x):.1%}"
    )

    models = {
        "home_score": make_model(),
        "away_score": make_model(),
    }

    for target, model in models.items():
        model.fit(x_train, y_train[target])
        model.get_booster().save_model(str(output_dir / f"xgb_{target}.json"))

        predictions = model.predict(x_test)
        mae = mean_absolute_error(y_test[target], predictions)
        rmse = math.sqrt(mean_squared_error(y_test[target], predictions))
        print(f"{target}: MAE={mae:.3f}, RMSE={rmse:.3f}")

    with (output_dir / "encodings.json").open("w", encoding="utf-8") as file:
        json.dump(encoding, file, ensure_ascii=False, indent=2)

    print(f"Zapisano modele i kodowanie w: {output_dir}")


def load_encoding(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def prepare_prediction_row(
    home_team: str,
    away_team: str,
    date: str,
    neutral: bool,
    encoding: dict,
) -> pd.DataFrame:
    home_features = encoding.get("latest_team_features", {}).get(home_team, {})
    away_features = encoding.get("latest_team_features", {}).get(away_team, {})
    row = pd.DataFrame(
        [
            {
                "date": date,
                "home_team": home_team,
                "away_team": away_team,
                "neutral": neutral,
                "home_elo_before": home_features.get("elo"),
                "away_elo_before": away_features.get("elo"),
                "home_avg_goals_last_5": home_features.get("avg_goals_last_5"),
                "away_avg_goals_last_5": away_features.get("avg_goals_last_5"),
                "home_avg_conceded_last_5": home_features.get("avg_conceded_last_5"),
                "away_avg_conceded_last_5": away_features.get("avg_conceded_last_5"),
                "home_winrate_last_10": home_features.get("winrate_last_10"),
                "away_winrate_last_10": away_features.get("winrate_last_10"),
            }
        ]
    )
    if "home_elo_expected" in encoding.get("numeric_columns", []):
        home_elo = row.loc[0, "home_elo_before"]
        away_elo = row.loc[0, "away_elo_before"]
        if pd.notna(home_elo) and pd.notna(away_elo):
            home_adjustment = 0.0 if neutral else 100.0
            home_expected = 1.0 / (1.0 + 10.0 ** ((away_elo - (home_elo + home_adjustment)) / 400.0))
            row["home_elo_expected"] = home_expected
            row["away_elo_expected"] = 1.0 - home_expected
    row = add_date_features(row)
    row = normalize_neutral_column(row)
    return encode_features(row, encoding)


def predict(args: argparse.Namespace) -> None:
    model_dir = Path(args.model_dir)
    encoding = load_encoding(model_dir / "encodings.json")
    x = prepare_prediction_row(
        home_team=args.home_team,
        away_team=args.away_team,
        date=args.date,
        neutral=args.neutral,
        encoding=encoding,
    )

    predictions = {}
    for target in TARGET_COLUMNS:
        model = xgb.Booster()
        model.load_model(str(model_dir / f"xgb_{target}.json"))
        raw_score = float(model.predict(xgb.DMatrix(x))[0])
        predictions[target] = max(0, round(raw_score))

    print(json.dumps(predictions, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trenuje modele XGBoost do predykcji home_score i away_score."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--csv", default="results_with_elo.csv")
    train_parser.add_argument("--output-dir", default="models")
    train_parser.add_argument("--test-size", type=float, default=0.2)
    train_parser.set_defaults(func=train)

    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("--model-dir", default="models")
    predict_parser.add_argument("--home-team", required=True)
    predict_parser.add_argument("--away-team", required=True)
    predict_parser.add_argument("--date", required=True)
    predict_parser.add_argument("--neutral", action="store_true")
    predict_parser.set_defaults(func=predict)

    return parser.parse_args()


if __name__ == "__main__":
    parsed_args = parse_args()
    parsed_args.func(parsed_args)
