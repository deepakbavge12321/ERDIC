from collections.abc import Iterable, Mapping
from pathlib import Path

from erdic.core.config import Settings


def track(
    settings: Settings, run_name: str, parameters: Mapping[str, str | int | float],
    metrics: Mapping[str, float], files: Iterable[Path],
) -> str | None:
    if not settings.mlflow_tracking_uri:
        return None
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError("install erdic[tracking] for MLflow") from exc
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(dict(parameters))
        mlflow.log_metrics(dict(metrics))
        for path in files:
            mlflow.log_artifact(str(path))
        return run.info.run_id
