from __future__ import annotations

from edgechat.observability.logging import get_logger

logger = get_logger("edgechat.registry.model")


class ModelRegistry:
    def __init__(self, tracking_uri: str = "http://localhost:5000"):
        self.tracking_uri = tracking_uri

    def register(
        self,
        model_path: str,
        name: str = "edgechat-1.5b-instruct",
        tags: dict | None = None,
    ) -> str:
        import mlflow

        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment("edgechat-registry")

        with mlflow.start_run():
            mlflow.log_artifacts(model_path, artifact_path="model")
            run_id = mlflow.active_run().info.run_id

        model_uri = f"runs:/{run_id}/model"
        result = mlflow.register_model(model_uri, name)

        logger.info("model_registered", name=name, version=result.version, run_id=run_id)
        return result.version

    def transition_stage(
        self,
        name: str = "edgechat-1.5b-instruct",
        version: str = "1",
        stage: str = "staging",
    ) -> None:
        import mlflow

        client = mlflow.tracking.MlflowClient(tracking_uri=self.tracking_uri)
        client.transition_model_version_stage(
            name=name,
            version=version,
            stage=stage,
        )

        logger.info("model_stage_transitioned", name=name, version=version, stage=stage)

    def get_latest_version(
        self,
        name: str = "edgechat-1.5b-instruct",
        stage: str | None = None,
    ) -> dict:
        import mlflow

        client = mlflow.tracking.MlflowClient(tracking_uri=self.tracking_uri)

        if stage:
            versions = client.get_latest_versions(name, stages=[stage])
        else:
            versions = client.search_model_versions(f"name='{name}'")

        if not versions:
            return {}

        latest = versions[0]
        return {
            "name": latest.name,
            "version": latest.version,
            "stage": latest.current_stage,
            "run_id": latest.run_id,
        }
