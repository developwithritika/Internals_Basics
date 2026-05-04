import json
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

from train import EXPERIMENT_NAME, MLRUNS_DIR, MODELS_DIR, RESULTS_DIR, configure_mlflow


REGISTERED_MODEL_NAME = "payflow-processing-seconds-predictor"


def wait_until_ready(client: MlflowClient, name: str, version: str):
    for _ in range(30):
        model_version = client.get_model_version(name=name, version=version)
        if model_version.status == "READY":
            return model_version
    return client.get_model_version(name=name, version=version)


def main() -> None:
    configure_mlflow()
    client = MlflowClient(
        tracking_uri=MLRUNS_DIR.resolve().as_uri(),
        registry_uri=MLRUNS_DIR.resolve().as_uri(),
    )
    metadata = json.loads(
        (MODELS_DIR / "best_model_metadata.json").read_text(encoding="utf-8")
    )
    run_id = metadata["run_id"]
    source = f"runs:/{run_id}/model"

    registered = mlflow.register_model(source, REGISTERED_MODEL_NAME)
    model_version = wait_until_ready(
        client,
        REGISTERED_MODEL_NAME,
        registered.version,
    )
    client.set_model_version_tag(
        REGISTERED_MODEL_NAME,
        model_version.version,
        "source_run_id",
        run_id,
    )
    client.set_model_version_tag(
        REGISTERED_MODEL_NAME,
        model_version.version,
        "source_experiment",
        EXPERIMENT_NAME,
    )

    payload = {
        "registered_model_name": REGISTERED_MODEL_NAME,
        "version": int(model_version.version),
        "run_id": run_id,
        "source_metric": "rmse",
        "source_metric_value": metadata["rmse"],
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "step3_s6.json").write_text(
        json.dumps(payload, indent=4),
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=4))


if __name__ == "__main__":
    main()
