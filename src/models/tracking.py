"""Experiment tracking with MLflow. Local by default: runs go to ./mlflow.db, viewable with `make mlflow-ui`."""
import mlflow

from src.paths import ROOT

EXPERIMENT = "property-price"
# MLflow 3 retired the plain-folder store; a local SQLite file is the free, zero-setup replacement.
DEFAULT_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"


def track(run_name: str, params: dict, metrics: dict, tracking_uri: str | None = None, tags: dict | None = None) -> None:
    mlflow.set_tracking_uri(tracking_uri or DEFAULT_URI)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        if tags:
            mlflow.set_tags(tags)
