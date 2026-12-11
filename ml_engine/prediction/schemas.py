"""Input and output value objects for predictions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class PredictionRequest:
    commodity: str
    market: str
    variety: str
    horizon_days: int


@dataclass(frozen=True)
class PredictionResponse:
    commodity: str
    market: str
    variety: str
    horizon_days: int
    last_observed_date: str
    last_observed_price: float
    predicted_price: float
    forecast_change_percent: float
    historical_trend_percent: float | None
    explanation: str
    price_unit: str
    model_type: str
    model_version: str
    status: str = "success"
    data_freshness_status: str = "fresh"
    days_since_last_observation: int = 0
    stale_data_warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
