import mlflow
from mlflow import MlflowClient
from sklearn.ensemble import RandomForestClassifier

from shared_types import MLFlowRunId

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
DEFAULT_EXPERIMENT_NAME = "iris"
DEFAULT_RUN_NAME = "training_random_forest"
MODEL_ARTIFACT_NAME = "random_forest_model"
# sklearn trees are not in skops' default trusted list
SKOPS_TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]


def delete_previous_runs(experiment_id: str, run_name: str) -> None:
    client = MlflowClient()
    previous_runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.`mlflow.runName` = '{run_name}'",
        output_format="list",
    )

    for previous_run in previous_runs:
        client.delete_run(previous_run.info.run_id)


def register_classifier_into_mlflow(
    classifier: RandomForestClassifier,
    tracking_uri: str = DEFAULT_TRACKING_URI,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    run_name: str = DEFAULT_RUN_NAME,
) -> MLFlowRunId:
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.set_experiment(experiment_name)

    delete_previous_runs(experiment.experiment_id, run_name)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(_loggable_params(classifier))
        mlflow.sklearn.log_model(
            classifier,
            name=MODEL_ARTIFACT_NAME,
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )

        return MLFlowRunId(run.info.run_id)


def _loggable_params(classifier: RandomForestClassifier) -> dict:
    return {
        name: value
        for name, value in classifier.get_params().items()
        if isinstance(value, (str, int, float, bool))
    }
