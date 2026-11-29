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
        from mlflow.environment_variables import MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT
    except ImportError as exc:
        raise RuntimeError("install erdic[tracking] for MLflow") from exc
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment)
    # The client's emoji-bearing console message can abort run finalization on Windows.
    previous = MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT.get_raw()
    MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT.set(True)
    try:
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(dict(parameters))
            mlflow.log_metrics(dict(metrics))
            for path in files:
                mlflow.log_artifact(str(path))
            return run.info.run_id
    finally:
        if previous is None:
            MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT.unset()
        else:
            MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT.set(previous)
