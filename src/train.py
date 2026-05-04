import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "training_data.csv"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
MLRUNS_DIR = ROOT / "mlruns"
EXPERIMENT_NAME = "payflow-processing-seconds"
TEAM_TAG = "ml_engineering"
FEATURE_COLUMNS = [
    "txn_amount",
    "merchant_risk_score",
    "is_international",
    "gateway_load",
]
TARGET_COLUMN = "processing_seconds"


def configure_mlflow() -> None:
    tracking_uri = MLRUNS_DIR.resolve().as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)


def load_split():
    df = pd.read_csv(DATA_PATH)
    x = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    return train_test_split(x, y, test_size=0.2, random_state=42)


def rmse_score(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def json_ready_params(model) -> dict:
    params = {}
    for key, value in model.get_params().items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            params[key] = value
        else:
            params[key] = str(value)
    return params


def candidate_models(random_state: int = 42) -> dict:
    return {
        "RandomForest": RandomForestRegressor(
            n_estimators=100,
            max_depth=None,
            random_state=random_state,
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=random_state,
        ),
    }


def train_and_log_model(model_name: str, model, x_train, x_test, y_train, y_test) -> dict:
    with mlflow.start_run(run_name=model_name) as run:
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        mae = float(mean_absolute_error(y_test, predictions))
        rmse = rmse_score(y_test, predictions)

        mlflow.log_params(json_ready_params(model))
        mlflow.log_metrics({"mae": mae, "rmse": rmse})
        mlflow.set_tag("team", TEAM_TAG)
        mlflow.set_tag("model_name", model_name)
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            input_example=x_train.head(1),
        )

        return {
            "name": model_name,
            "mae": mae,
            "rmse": rmse,
            "run_id": run.info.run_id,
            "model": model,
        }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=4), encoding="utf-8")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    configure_mlflow()

    x_train, x_test, y_train, y_test = load_split()
    runs = [
        train_and_log_model(name, model, x_train, x_test, y_train, y_test)
        for name, model in candidate_models(random_state=42).items()
    ]
    best = min(runs, key=lambda item: item["rmse"])

    joblib.dump(best["model"], MODELS_DIR / "best_model.joblib")
    metadata = {
        "model_name": best["name"],
        "version": "1.0",
        "run_id": best["run_id"],
        "rmse": best["rmse"],
        "mae": best["mae"],
    }
    write_json(MODELS_DIR / "best_model_metadata.json", metadata)

    result = {
        "experiment_name": EXPERIMENT_NAME,
        "models": [
            {"name": item["name"], "mae": item["mae"], "rmse": item["rmse"]}
            for item in runs
        ],
        "best_model": best["name"],
        "best_metric_name": "rmse",
        "best_metric_value": best["rmse"],
    }
    write_json(RESULTS_DIR / "step1_s1.json", result)
    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()
