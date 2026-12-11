"""Load fitted prediction models from registry artifact paths."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .exceptions import MissingModelArtifactError, ModelLoadError


class ModelLoader:
    """Load XGBoost estimators, resolving artifacts relative to the project root."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = Path(project_root)

    def artifact_path(self, registry_entry: dict[str, Any]) -> Path:
        relative_path = registry_entry.get("model_artifact_path")
        if not relative_path:
            raise MissingModelArtifactError(
                f"Registry entry for {registry_entry.get('crop')} "
                f"{registry_entry.get('forecast_horizon_days')}-day has no model artifact path."
            )
        path = self.project_root / relative_path
        if not path.is_file():
            raise MissingModelArtifactError(f"Model artifact does not exist: {path}")
        return path

    def load(self, registry_entry: dict[str, Any]):
        path = self.artifact_path(registry_entry)
        try:
            from xgboost import XGBRegressor

            model = XGBRegressor()
            model.load_model(str(path))
            return model
        except Exception as error:
            raise ModelLoadError(f"Could not load model artifact {path}: {error}") from error
