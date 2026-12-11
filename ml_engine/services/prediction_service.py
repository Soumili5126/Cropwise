"""Backward-compatible import location for the canonical prediction service."""

from ml_engine.prediction.prediction_service import PredictionService, predict_price

__all__ = ["PredictionService", "predict_price"]
