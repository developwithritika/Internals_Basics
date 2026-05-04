import json

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from register_model import REGISTERED_MODEL_NAME, wait_until_ready
from train import (
    EXPERIMENT_NAME,
    MLRUNS_DIR,
    RESULTS_DIR,
    TEAM_TAG,
    candidate_models,
    configure_mlflow,
    json_ready_params,
    load_split,
    rmse_score,
)
from sklearn.metrics import mean_absolute_error


ALIAS_NAME = "champion"


def train_challenger(best_model_name: str) -> dict:
    x_train, x_test, y_train, y_test = load_split()
    model = candidate_models(random_state=99)[best_model_name]

    with mlflow.start_run(run_name=f"{best_model_name}-challenger-rs99") as run:
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        mae = float(mean_absolute_error(y_test, predictions))
        rmse = rmse_score(y_test, predictions)
        mlflow.log_params(json_ready_params(model))
        mlflow.log_metrics({"mae": mae, "rmse": rmse})
        mlflow.set_tag("team", TEAM_TAG)
        mlflow.set_tag("model_name", best_model_name)
        mlflow.set_tag("variant", "random_state_99")
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            input_example=x_train.head(1),
        )
        return {
            "run_id": run.info.run_id,
            "rmse": rmse,
            "mae": mae,
        }


def main() -> None:
    configure_mlflow()
    client = MlflowClient(
        tracking_uri=MLRUNS_DIR.resolve().as_uri(),
        registry_uri=MLRUNS_DIR.resolve().as_uri(),
    )

    step1 = json.loads((RESULTS_DIR / "step1_s1.json").read_text(encoding="utf-8"))
    step3 = json.loads((RESULTS_DIR / "step3_s6.json").read_text(encoding="utf-8"))
    current_champion_version = str(step3["version"])
    champion_rmse = float(step3["source_metric_value"])
    client.set_registered_model_alias(
        REGISTERED_MODEL_NAME,
        ALIAS_NAME,
        current_champion_version,
    )

    challenger = train_challenger(step1["best_model"])
    registered = mlflow.register_model(
        f"runs:/{challenger['run_id']}/model",
        REGISTERED_MODEL_NAME,
    )
    challenger_version = wait_until_ready(
        client,
        REGISTERED_MODEL_NAME,
        registered.version,
    )
    client.set_model_version_tag(
        REGISTERED_MODEL_NAME,
        challenger_version.version,
        "source_run_id",
        challenger["run_id"],
    )
    client.set_model_version_tag(
        REGISTERED_MODEL_NAME,
        challenger_version.version,
        "source_experiment",
        EXPERIMENT_NAME,
    )

    if challenger["rmse"] < champion_rmse:
        champion_version = str(challenger_version.version)
        action = "promoted"
        client.set_registered_model_alias(
            REGISTERED_MODEL_NAME,
            ALIAS_NAME,
            champion_version,
        )
    else:
        champion_version = current_champion_version
        action = "kept"

    payload = {
        "registered_model_name": REGISTERED_MODEL_NAME,
        "alias_name": ALIAS_NAME,
        "champion_version": int(champion_version),
        "challenger_version": int(challenger_version.version),
        "action": action,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "step4_s7.json").write_text(
        json.dumps(payload, indent=4),
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=4))


if __name__ == "__main__":
    main()
