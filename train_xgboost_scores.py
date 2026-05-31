import argparse
import json
import math
from pathlib import Path

import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor


DROP_COLUMNS = ["tournament", "city", "country"]
TARGET_COLUMNS = ["home_score", "away_score"]
CATEGORICAL_COLUMNS = ["home_team", "away_team"]
DATE_COLUMN = "date"
NEUTRAL_COLUMN = "neutral"


def build_encoders(df: pd.DataFrame) -> dict:
    encoders = {}
    for column in CATEGORICAL_COLUMNS:
        values = sorted(df[column].dropna().astype(str).unique())
        encoders[column] = {value: idx for idx, value in enumerate(values)}

    return {
        "categorical": encoders,
        "unknown_value": -1,
        "drop_columns": DROP_COLUMNS,
        "target_columns": TARGET_COLUMNS,
        "feature_columns": [
            "home_team",
            "away_team",
            "neutral",
            "year",
            "month",
            "day",
            "day_of_week",
        ],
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
    unknown_value = encoding["unknown_value"]

    for column, mapping in encoding["categorical"].items():
        result[column] = (
            result[column]
            .astype(str)
            .map(mapping)
            .fillna(unknown_value)
            .astype(int)
        )

    return result[encoding["feature_columns"]].fillna(0)


def prepare_training_data(csv_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    df = pd.read_csv(csv_path)
    df = df.drop(columns=DROP_COLUMNS, errors="ignore")
    df = df.dropna(subset=TARGET_COLUMNS + CATEGORICAL_COLUMNS + [DATE_COLUMN])

    encoding = build_encoders(df)
    features = add_date_features(df.drop(columns=TARGET_COLUMNS))
    features = normalize_neutral_column(features)
    x = encode_features(features, encoding)
    y = df[TARGET_COLUMNS].astype(float)
    return x, y, encoding


def make_model(random_state: int) -> XGBRegressor:
    return XGBRegressor(
        objective="reg:squarederror",
        n_estimators=500,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=random_state,
        n_jobs=-1,
    )


def train(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    x, y, encoding = prepare_training_data(Path(args.csv))
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    models = {
        "home_score": make_model(args.random_state),
        "away_score": make_model(args.random_state),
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
    row = pd.DataFrame(
        [
            {
                "date": date,
                "home_team": home_team,
                "away_team": away_team,
                "neutral": neutral,
            }
        ]
    )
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
    train_parser.add_argument("--csv", default="results.csv")
    train_parser.add_argument("--output-dir", default="models")
    train_parser.add_argument("--test-size", type=float, default=0.2)
    train_parser.add_argument("--random-state", type=int, default=42)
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
