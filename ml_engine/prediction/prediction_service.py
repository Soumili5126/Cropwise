"""Registry-driven local prediction service for crop modal prices."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .exceptions import (
    InvalidPriceError,
    ModelLoadError,
    NoHistoricalObservationsError,
    PredictionError,
    RegistryError,
    UnsupportedCommodityError,
    UnsupportedHorizonError,
)
from .feature_builder import FeatureBuilder, PRICE_UNIT
from .freshness import configured_max_staleness_days
from .model_loader import ModelLoader
from .schemas import PredictionRequest, PredictionResponse

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY_PATH = PROJECT_ROOT / "ml_engine" / "models" / "model_registry.json"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"


class PredictionService:
    """Execute the selected strategy recorded for a crop and horizon.

    Model selection is read from ``model_registry.json`` on each request so the
    registry remains the single source of truth. Historical features are
    rebuilt with the project's existing feature engineer from cleaned CSVs.
    """

    def __init__(
        self,
        registry_path: Path = DEFAULT_REGISTRY_PATH,
        processed_dir: Path = DEFAULT_PROCESSED_DIR,
        project_root: Path = PROJECT_ROOT,
        model_loader: Any | None = None,
        max_staleness_days: int | None = None,
        as_of_date: date | None = None,
    ) -> None:
        self.registry_path = Path(registry_path)
        self.feature_builder = FeatureBuilder(Path(processed_dir))
        self.model_loader = model_loader or ModelLoader(Path(project_root))
        self.max_staleness_days = (
            configured_max_staleness_days() if max_staleness_days is None else max_staleness_days
        )
        if isinstance(self.max_staleness_days, bool) or not isinstance(self.max_staleness_days, int):
            raise ValueError("max_staleness_days must be a non-negative integer.")
        if self.max_staleness_days < 0:
            raise ValueError("max_staleness_days must be a non-negative integer.")
        self.as_of_date = as_of_date or date.today()

    def _load_registry(self) -> dict[str, Any]:
        if not self.registry_path.is_file():
            raise RegistryError(f"Model registry does not exist: {self.registry_path}")
        try:
            registry = json.loads(self.registry_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise RegistryError(f"Could not read model registry {self.registry_path}: {error}") from error
        if not isinstance(registry, dict) or not isinstance(registry.get("models"), list):
            raise RegistryError("Model registry must contain a models list.")
        return registry

    @staticmethod
    def _request(commodity: str, market: str, variety: str, horizon_days: int) -> PredictionRequest:
        commodity_name = str(commodity).strip()
        market_name = str(market).strip()
        variety_name = str(variety).strip()
        if not commodity_name:
            raise UnsupportedCommodityError("commodity must not be blank.")
        if not market_name:
            raise NoHistoricalObservationsError("market must not be blank.")
        if not variety_name:
            raise NoHistoricalObservationsError("variety must not be blank.")
        if isinstance(horizon_days, bool):
            raise UnsupportedHorizonError("horizon_days must be 1 or 7.")
        try:
            horizon = int(horizon_days)
        except (TypeError, ValueError) as error:
            raise UnsupportedHorizonError("horizon_days must be 1 or 7.") from error
        if isinstance(horizon_days, str):
            is_integer_value = horizon_days.strip() in {"1", "7"}
        else:
            is_integer_value = horizon == horizon_days
        if not is_integer_value or horizon not in (1, 7):
            raise UnsupportedHorizonError(f"Unsupported horizon {horizon_days!r}; supported values are 1 and 7.")
        return PredictionRequest(commodity_name, market_name, variety_name, horizon)

    @staticmethod
    def _registry_entry(registry: dict[str, Any], request: PredictionRequest) -> dict[str, Any]:
        entries = [item for item in registry["models"] if isinstance(item, dict)]
        crop = request.commodity.casefold()
        crop_entries = [item for item in entries if str(item.get("crop", "")).casefold() == crop]
        if not crop_entries:
            supported = sorted({str(item.get("crop")) for item in entries if item.get("crop")})
            raise UnsupportedCommodityError(
                f"Unsupported commodity {request.commodity!r}; registry supports {supported}."
            )
        entry = next(
            (item for item in crop_entries if item.get("forecast_horizon_days") == request.horizon_days),
            None,
        )
        if entry is None:
            supported_horizons = sorted({item.get("forecast_horizon_days") for item in crop_entries})
            raise UnsupportedHorizonError(
                f"Horizon {request.horizon_days} is not registered for {request.commodity}; "
                f"available horizons: {supported_horizons}."
            )
        if not entry.get("model_version") or not entry.get("selected_algorithm"):
            raise RegistryError("The selected registry entry lacks model_version or selected_algorithm metadata.")
        return entry

    @staticmethod
    def _xgboost_covers_series(entry: dict[str, Any], request: PredictionRequest) -> bool:
        eligible = entry.get("eligible_market_variety_combinations", [])
        return any(
            str(item.get("Market")) == request.market and str(item.get("Variety")) == request.variety
            for item in eligible if isinstance(item, dict)
        )

    def predict(
        self, commodity: str, market: str, variety: str, horizon_days: int,
    ) -> dict[str, Any]:
        """Return a validated prediction dictionary or raise a domain exception."""
        request = self._request(commodity, market, variety, horizon_days)
        registry = self._load_registry()
        entry = self._registry_entry(registry, request)
        crop = str(entry["crop"]).casefold()
        source_data = self.feature_builder.load_crop_history(crop)
        latest = self.feature_builder.latest_raw_observation(
            source_data, request.commodity, request.market, request.variety,
            as_of_date=self.as_of_date,
        )
        last_price = float(latest["Modal_Price"])
        last_date = latest["Arrival_Date"].strftime("%Y-%m-%d")
        exact_series = source_data.loc[
            source_data["Commodity"].astype("string").str.strip().str.casefold().eq(request.commodity.casefold())
            & source_data["Market"].astype("string").eq(request.market)
            & source_data["Variety"].astype("string").eq(request.variety)
        ].copy()
        exact_series["Arrival_Date"] = pd.to_datetime(exact_series["Arrival_Date"], errors="coerce")
        exact_series["Modal_Price"] = pd.to_numeric(exact_series["Modal_Price"], errors="coerce")
        earlier = exact_series.loc[
            exact_series["Arrival_Date"].lt(latest["Arrival_Date"])
            & exact_series["Modal_Price"].gt(0)
            & np.isfinite(exact_series["Modal_Price"])
        ]
        previous_dates = earlier["Arrival_Date"].dropna()
        historical_trend = None
        if not previous_dates.empty:
            previous_date = previous_dates.max()
            previous_rows = earlier.loc[earlier["Arrival_Date"].eq(previous_date)]
            if len(previous_rows) == 1:
                previous_price = float(previous_rows.iloc[0]["Modal_Price"])
                historical_trend = (last_price / previous_price - 1.0) * 100.0
        days_since_last_observation = (self.as_of_date - latest["Arrival_Date"].date()).days
        is_stale = days_since_last_observation > self.max_staleness_days
        stale_warning = None
        if is_stale:
            stale_warning = (
                f"Latest observation is {days_since_last_observation} days old, exceeding the configured "
                f"maximum of {self.max_staleness_days} days. Treat this forecast as stale."
            )
        algorithm = str(entry["selected_algorithm"]).casefold()
        fallback = (request.horizon_days == 1 and algorithm == "xgboost"
                    and not self._xgboost_covers_series(entry, request))
        if fallback:
            algorithm = "persistence"

        if algorithm == "persistence":
            predicted = last_price
        elif algorithm == "xgboost":
            if not self._xgboost_covers_series(entry, request):
                raise NoHistoricalObservationsError(
                    "The XGBoost artifact was not trained for this exact market-variety combination."
                )
            model_row = self.feature_builder.build_latest_model_row(
                source_data, request.commodity, request.market, request.variety,
                latest["Arrival_Date"], entry,
            )
            try:
                model = self.model_loader.load(entry)
                prediction_values = np.asarray(model.predict(model_row), dtype=float).reshape(-1)
            except PredictionError:
                raise
            except Exception as error:
                raise ModelLoadError(f"Could not execute the registered model: {error}") from error
            if prediction_values.size != 1:
                raise InvalidPriceError(
                    f"The registered model returned {prediction_values.size} values for one request."
                )
            predicted = float(prediction_values[0])
        else:
            raise RegistryError(f"Unsupported strategy {algorithm!r} in the selected registry entry.")

        if not np.isfinite(predicted) or predicted <= 0:
            raise InvalidPriceError(f"Prediction must be finite and positive; model returned {predicted!r}.")
        forecast_change = (predicted / last_price - 1.0) * 100.0
        if historical_trend is None:
            trend_text = "A previous valid observation is unavailable, so no historical trend is reported."
        else:
            direction = "up" if historical_trend > 0 else "down" if historical_trend < 0 else "unchanged"
            trend_text = f"The last observed price was {direction} {abs(historical_trend):.1f}% from the prior observation."
        explanation = (
            f"The {request.horizon_days}-day estimate is {abs(forecast_change):.1f}% "
            f"{'above' if forecast_change > 0 else 'below' if forecast_change < 0 else 'equal to'} "
            f"the last observed modal price. {trend_text}"
        )
        if fallback:
            explanation += " The one-day model does not cover this market and variety, so this baseline carries forward the latest observed price."
        response = PredictionResponse(
            commodity=crop,
            market=request.market,
            variety=request.variety,
            horizon_days=request.horizon_days,
            last_observed_date=last_date,
            last_observed_price=last_price,
            predicted_price=predicted,
            forecast_change_percent=forecast_change,
            historical_trend_percent=historical_trend,
            explanation=explanation,
            price_unit=PRICE_UNIT,
            model_type=algorithm,
            model_version="persistence-fallback-v1" if fallback else str(entry["model_version"]),
            status="stale_data" if is_stale else "success",
            data_freshness_status="stale" if is_stale else "fresh",
            days_since_last_observation=days_since_last_observation,
            stale_data_warning=stale_warning,
        )
        return response.to_dict()


def predict_price(
    commodity: str, market: str, variety: str, horizon_days: int,
) -> dict[str, Any]:
    """Convenience entry point using repository defaults."""
    return PredictionService().predict(commodity, market, variety, horizon_days)
