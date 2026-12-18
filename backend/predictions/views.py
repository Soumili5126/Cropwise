"""HTTP views wrapping the existing ML prediction service."""

from __future__ import annotations

import math
import re
import logging
import json
from functools import lru_cache
from datetime import date

import pandas as pd

from django.conf import settings
from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

from ml_engine.prediction.exceptions import (
    InsufficientHistoryError,
    InvalidPriceError,
    MissingFeaturesError,
    MissingModelArtifactError,
    ModelLoadError,
    NoHistoricalObservationsError,
    PredictionError,
    RegistryError,
    UnknownMarketError,
    UnknownVarietyError,
    UnsupportedCommodityError,
    UnsupportedHorizonError,
)
from ml_engine.prediction.prediction_service import PredictionService

from . import catalog
from .district_availability import build_catalogue
from .catalog import CatalogError
from .serializers import DistrictExplorerRequestSerializer, DistrictExplorerSerializer, PredictionRequestSerializer
from .research_progress import build_research_progress
from .research_readiness import build_research_readiness
from .research_observations import ResearchArtifactError, build_observation_explorer
from .monitoring import (
    filtered_forecasts, monitoring_metrics, monitoring_summary, record_successful_forecast,
)
from ml_engine.evaluation.data_refresh_monitoring import (
    DataRefreshMonitoringError, build_monitoring_data, redact_secrets,
)
from ml_engine.evaluation.model_readiness_tracking import (
    ModelReadinessTrackingError, build_model_readiness_report,
)

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_prediction_service() -> PredictionService:
    """Build a single service instance from configured project paths."""
    return PredictionService(
        registry_path=settings.ML_ENGINE_REGISTRY_PATH,
        processed_dir=settings.ML_ENGINE_PROCESSED_DIR,
        project_root=settings.PROJECT_ROOT,
    )


PREDICTION_ERROR_STATUS = (
    (UnsupportedCommodityError, status.HTTP_400_BAD_REQUEST, "unsupported_commodity"),
    (UnsupportedHorizonError, status.HTTP_400_BAD_REQUEST, "unsupported_horizon"),
    (UnknownMarketError, status.HTTP_404_NOT_FOUND, "unknown_market"),
    (UnknownVarietyError, status.HTTP_404_NOT_FOUND, "unknown_variety"),
    (NoHistoricalObservationsError, status.HTTP_404_NOT_FOUND, "no_historical_observations"),
    (InsufficientHistoryError, status.HTTP_422_UNPROCESSABLE_ENTITY, "insufficient_history"),
    (MissingModelArtifactError, status.HTTP_503_SERVICE_UNAVAILABLE, "missing_model_artifact"),
    (ModelLoadError, status.HTTP_503_SERVICE_UNAVAILABLE, "model_unavailable"),
    (RegistryError, status.HTTP_503_SERVICE_UNAVAILABLE, "registry_unavailable"),
    (MissingFeaturesError, status.HTTP_503_SERVICE_UNAVAILABLE, "prediction_features_unavailable"),
    (InvalidPriceError, status.HTTP_422_UNPROCESSABLE_ENTITY, "invalid_prediction_price"),
    (PredictionError, status.HTTP_500_INTERNAL_SERVER_ERROR, "prediction_error"),
)


def _error_response(code: str, message: str, http_status: int, details=None) -> Response:
    return Response(
        {"success": False, "error": {"code": code, "message": message, "details": details}},
        status=http_status,
    )


class HealthView(APIView):
    authentication_classes = []
    permission_classes = []

    def get(self, request):
        return Response({"success": True, "data": {"status": "ok", "service": "crop-price-prediction-api"}})


class DistrictAvailabilityView(APIView):
    authentication_classes = []
    permission_classes = []

    def get(self, request):
        return Response({"success": True, "data": build_catalogue()})


class CommoditiesView(APIView):
    authentication_classes = []
    permission_classes = []

    def get(self, request):
        try:
            commodities = catalog.supported_commodities()
        except CatalogError as error:
            return _error_response("catalog_unavailable", str(error), status.HTTP_503_SERVICE_UNAVAILABLE)
        return Response({"success": True, "data": {"commodities": commodities}})


class MarketsView(APIView):
    authentication_classes = []
    permission_classes = []

    def get(self, request):
        commodity = (request.query_params.get("commodity") or "").strip()
        if not commodity:
            return _error_response("invalid_query", "Query parameter 'commodity' is required.", status.HTTP_400_BAD_REQUEST)
        try:
            markets = catalog.markets_for(commodity)
        except ValueError as error:
            return _error_response("unsupported_commodity", str(error), status.HTTP_400_BAD_REQUEST)
        except CatalogError as error:
            return _error_response("catalog_unavailable", str(error), status.HTTP_503_SERVICE_UNAVAILABLE)
        return Response({"success": True, "data": {"commodity": commodity.casefold(), "markets": markets}})


class VarietiesView(APIView):
    authentication_classes = []
    permission_classes = []

    def get(self, request):
        commodity = (request.query_params.get("commodity") or "").strip()
        market = (request.query_params.get("market") or "").strip()
        if not commodity or not market:
            missing = [key for key, value in (("commodity", commodity), ("market", market)) if not value]
            return _error_response(
                "invalid_query", f"Query parameter(s) {', '.join(repr(key) for key in missing)} required.",
                status.HTTP_400_BAD_REQUEST,
            )
        try:
            varieties = catalog.varieties_for(commodity, market)
        except ValueError as error:
            return _error_response("unsupported_commodity", str(error), status.HTTP_400_BAD_REQUEST)
        except CatalogError as error:
            return _error_response("catalog_unavailable", str(error), status.HTTP_503_SERVICE_UNAVAILABLE)
        if not varieties:
            return _error_response(
                "unknown_market", f"No varieties were found for exact market label {market!r}.",
                status.HTTP_404_NOT_FOUND,
            )
        return Response({
            "success": True,
            "data": {"commodity": commodity.casefold(), "market": market, "varieties": varieties},
        })


class PredictionView(APIView):
    authentication_classes = []
    permission_classes = []

    def post(self, request):
        serializer = PredictionRequestSerializer(data=request.data)
        if not serializer.is_valid():
            return _error_response(
                "invalid_request", "Request validation failed.", status.HTTP_400_BAD_REQUEST,
                serializer.errors,
            )
        values = serializer.validated_data
        try:
            result = get_prediction_service().predict(
                values["commodity"], values["market"], values["variety"], values["horizon_days"],
            )
        except PredictionError as error:
            for error_class, http_status, code in PREDICTION_ERROR_STATUS:
                if isinstance(error, error_class):
                    return _error_response(code, str(error), http_status)
            return _error_response("prediction_error", str(error), status.HTTP_500_INTERNAL_SERVER_ERROR)
        try:
            record_successful_forecast(result)
        except Exception:
            # Forecast delivery remains available if monitoring storage is unavailable.
            logger.exception("Could not persist successful forecast to monitoring storage.")
        return Response({"success": True, "data": result}, status=status.HTTP_200_OK)


class PriceHistoryView(APIView):
    """Return actual cleaned observations for one exact market-variety series."""

    authentication_classes = []
    permission_classes = []
    required_parameters = ("commodity", "market", "variety")
    allowed_parameters = frozenset((*required_parameters, "start_date", "end_date"))
    required_columns = frozenset((
        "Arrival_Date", "Commodity", "Market", "Variety", "Min_Price", "Modal_Price", "Max_Price",
    ))

    @staticmethod
    def _parse_date(value: str | None, parameter: str) -> date | None:
        if value is None:
            return None
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            raise ValueError(f"{parameter} must use YYYY-MM-DD format.")
        try:
            return date.fromisoformat(value)
        except ValueError as error:
            raise ValueError(f"{parameter} is not a valid calendar date.") from error

    def get(self, request):
        unexpected = sorted(set(request.query_params) - self.allowed_parameters)
        if unexpected:
            return _error_response(
                "invalid_query", f"Unsupported query parameter(s): {', '.join(unexpected)}.",
                status.HTTP_400_BAD_REQUEST,
            )
        values = {name: (request.query_params.get(name) or "").strip() for name in self.required_parameters}
        missing = [name for name, value in values.items() if not value]
        if missing:
            return _error_response(
                "invalid_query", f"Required query parameter(s): {', '.join(missing)}.",
                status.HTTP_400_BAD_REQUEST,
            )

        try:
            start_date = self._parse_date(request.query_params.get("start_date"), "start_date")
            end_date = self._parse_date(request.query_params.get("end_date"), "end_date")
        except ValueError as error:
            return _error_response("invalid_date", str(error), status.HTTP_400_BAD_REQUEST)
        if start_date and end_date and start_date > end_date:
            return _error_response(
                "invalid_date_range", "start_date must be on or before end_date.",
                status.HTTP_400_BAD_REQUEST,
            )

        commodity = values["commodity"].casefold()
        market = values["market"]
        variety = values["variety"]
        try:
            data = catalog.read_crop_data(commodity)
        except ValueError as error:
            return _error_response("unsupported_commodity", str(error), status.HTTP_400_BAD_REQUEST)
        except CatalogError as error:
            return _error_response("history_unavailable", str(error), status.HTTP_503_SERVICE_UNAVAILABLE)

        missing_columns = sorted(self.required_columns - set(data.columns))
        if missing_columns:
            return _error_response(
                "history_unavailable", f"Processed data is missing required columns: {', '.join(missing_columns)}.",
                status.HTTP_503_SERVICE_UNAVAILABLE,
            )

        commodity_rows = data.loc[
            data["Commodity"].astype("string").str.strip().str.casefold().eq(commodity)
        ]
        market_rows = commodity_rows.loc[commodity_rows["Market"].astype("string").eq(market)]
        if market_rows.empty:
            return _error_response(
                "unknown_market", f"Unknown market {market!r} for {commodity}.", status.HTTP_404_NOT_FOUND,
            )
        series = market_rows.loc[market_rows["Variety"].astype("string").eq(variety)].copy()
        if series.empty:
            return _error_response(
                "unknown_variety", f"Unknown variety {variety!r} for exact market {market!r}.",
                status.HTTP_404_NOT_FOUND,
            )

        series["Arrival_Date"] = pd.to_datetime(series["Arrival_Date"], errors="coerce")
        for column in ("Min_Price", "Modal_Price", "Max_Price"):
            series[column] = pd.to_numeric(series[column], errors="coerce")
        valid = series["Arrival_Date"].notna()
        for column in ("Min_Price", "Modal_Price", "Max_Price"):
            valid &= series[column].map(lambda value: pd.notna(value) and math.isfinite(float(value)))
        series = series.loc[valid]
        if start_date is not None:
            series = series.loc[series["Arrival_Date"].dt.date >= start_date]
        if end_date is not None:
            series = series.loc[series["Arrival_Date"].dt.date <= end_date]
        series = series.sort_values("Arrival_Date", kind="stable")

        records = [
            {
                "date": row.Arrival_Date.strftime("%Y-%m-%d"),
                "modal_price": float(row.Modal_Price),
                "min_price": float(row.Min_Price),
                "max_price": float(row.Max_Price),
                "commodity": str(row.Commodity),
                "market": str(row.Market),
                "variety": str(row.Variety),
                "price_unit": "INR/quintal",
            }
            for row in series.itertuples(index=False)
        ]
        return Response({
            "success": True,
            "data": {
                "commodity": commodity,
                "market": market,
                "variety": variety,
                "price_unit": "INR/quintal",
                "total_records": len(records),
                "requested_date_range": {
                    "start_date": start_date.isoformat() if start_date else None,
                    "end_date": end_date.isoformat() if end_date else None,
                },
                "latest_observation_date": records[-1]["date"] if records else None,
                "records": records,
            },
        })


def _monitoring_filters(request):
    allowed = {"commodity", "market", "variety", "horizon_days", "model_type", "start_date", "end_date"}
    unexpected = sorted(set(request.query_params) - allowed)
    if unexpected:
        return None, _error_response(
            "invalid_query", f"Unsupported query parameter(s): {', '.join(unexpected)}.", status.HTTP_400_BAD_REQUEST,
        )
    filters = {}
    for key in ("commodity", "market", "variety", "model_type"):
        value = (request.query_params.get(key) or "").strip()
        if value:
            filters[key] = value
    raw_horizon = (request.query_params.get("horizon_days") or "").strip()
    if raw_horizon:
        if raw_horizon not in {"1", "7"}:
            return None, _error_response(
                "invalid_query", "horizon_days must be 1 or 7.", status.HTTP_400_BAD_REQUEST,
            )
        filters["horizon_days"] = int(raw_horizon)
    for name in ("start_date", "end_date"):
        raw = (request.query_params.get(name) or "").strip()
        if raw:
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
                return None, _error_response(
                    "invalid_date", f"{name} must use YYYY-MM-DD format.", status.HTTP_400_BAD_REQUEST,
                )
            try:
                filters[name] = date.fromisoformat(raw)
            except ValueError:
                return None, _error_response(
                    "invalid_date", f"{name} is not a valid calendar date.", status.HTTP_400_BAD_REQUEST,
                )
    if filters.get("start_date") and filters.get("end_date") and filters["start_date"] > filters["end_date"]:
        return None, _error_response(
            "invalid_date_range", "start_date must be on or before end_date.", status.HTTP_400_BAD_REQUEST,
        )
    return filters, None


class MonitoringSummaryView(APIView):
    authentication_classes = []
    permission_classes = []

    def get(self, request):
        filters, error = _monitoring_filters(request)
        if error:
            return error
        counts = monitoring_summary(filtered_forecasts(filters))
        return Response({"success": True, "data": {
            "total_forecasts": counts["total"],
            "evaluated_forecasts": counts["evaluated"],
            "pending_forecasts": counts["pending"],
            "not_evaluable_forecasts": counts["not_evaluable"],
            "filters": {key: value.isoformat() if isinstance(value, date) else value for key, value in filters.items()},
        }})


class MonitoringMetricsView(APIView):
    authentication_classes = []
    permission_classes = []

    def get(self, request):
        filters, error = _monitoring_filters(request)
        if error:
            return error
        query = filtered_forecasts(filters)
        counts = monitoring_summary(query)
        return Response({"success": True, "data": {
            "evaluated_forecasts": counts["evaluated"],
            "pending_forecasts": counts["pending"],
            "not_evaluable_forecasts": counts["not_evaluable"],
            "metrics": monitoring_metrics(query),
        }})


def _public_refresh_record(record):
    """Return a safe, compact refresh record without paths or raw API payloads."""
    if not record:
        return None
    fields = (
        "started_at", "ended_at", "duration_seconds", "status", "commodities", "days",
        "dry_run", "records_fetched", "records_accepted", "records_rejected",
        "records_processed", "exact_duplicates_removed", "conflicting_observation_groups",
        "records_added", "api_collection_status", "feature_generation",
        "training_dataset_preparation", "crops", "errors", "warnings",
    )
    result = {key: record[key] for key in fields if key in record}
    result = redact_secrets(result)
    for crop_info in (result.get("crops") or {}).values():
        if isinstance(crop_info, dict):
            crop_info.pop("files_updated", None)
            crop_info.pop("added_observation_keys", None)
            crop_info.pop("error", None)
    # Error text is intentionally omitted at this public endpoint: operators can
    # inspect redacted detail in the local report/history without exposing paths.
    result.pop("errors", None)
    return result


class DataMonitoringSummaryView(APIView):
    authentication_classes = []
    permission_classes = []

    def get(self, request):
        try:
            data = build_monitoring_data(settings.ML_ENGINE_PROCESSED_DIR, history_limit=10)
        except (DataRefreshMonitoringError, OSError, ValueError):
            logger.exception("Could not build data refresh monitoring summary.")
            return _error_response(
                "data_monitoring_unavailable", "Data refresh monitoring is temporarily unavailable.",
                status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        return Response({"success": True, "data": {
            "latest_refresh": _public_refresh_record(data["latest_refresh"]),
            "last_successful_refresh": _public_refresh_record(data["last_successful_refresh"]),
            "refresh_counts": data["refresh_counts"],
            "as_of_date": data["coverage"]["as_of_date"],
            "freshness_threshold_days": data["coverage"]["freshness_threshold_days"],
            "insufficient_history_observations": data["coverage"]["insufficient_history_observations"],
            "crops": data["coverage"]["crops"],
            "warnings": data["warnings"],
        }})


class DataRefreshHistoryView(APIView):
    authentication_classes = []
    permission_classes = []

    def get(self, request):
        raw_limit = request.query_params.get("limit", "20")
        if not raw_limit.isdigit() or not 1 <= int(raw_limit) <= 100:
            return _error_response("invalid_query", "limit must be an integer from 1 to 100.", status.HTTP_400_BAD_REQUEST)
        try:
            data = build_monitoring_data(settings.ML_ENGINE_PROCESSED_DIR, history_limit=int(raw_limit))
        except (DataRefreshMonitoringError, OSError, ValueError):
            logger.exception("Could not read data refresh history.")
            return _error_response(
                "data_monitoring_unavailable", "Data refresh history is temporarily unavailable.",
                status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        return Response({"success": True, "data": {
            "count": len(data["history"]),
            "refreshes": [_public_refresh_record(item) for item in data["history"]],
            "malformed_history_lines": data["history_malformed_lines"],
        }})


class MarketFreshnessView(APIView):
    authentication_classes = []
    permission_classes = []

    def get(self, request):
        unexpected = sorted(set(request.query_params) - {"commodity", "market", "variety"})
        if unexpected:
            return _error_response("invalid_query", f"Unsupported query parameter(s): {', '.join(unexpected)}.", status.HTTP_400_BAD_REQUEST)
        try:
            data = build_monitoring_data(settings.ML_ENGINE_PROCESSED_DIR, history_limit=1)
        except (DataRefreshMonitoringError, OSError, ValueError):
            logger.exception("Could not build market freshness data.")
            return _error_response(
                "data_monitoring_unavailable", "Market freshness data is temporarily unavailable.",
                status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        frame = data["freshness"]
        for column in ("commodity", "market", "variety"):
            value = (request.query_params.get(column) or "").strip()
            if value:
                field = {"commodity": "Commodity", "market": "Market", "variety": "Variety"}[column]
                if column == "commodity":
                    frame = frame.loc[frame[field].astype("string").str.casefold().eq(value.casefold())]
                else:
                    frame = frame.loc[frame[field].astype("string").eq(value)]
        return Response({"success": True, "data": {
            "as_of_date": data["coverage"]["as_of_date"],
            "freshness_threshold_days": data["coverage"]["freshness_threshold_days"],
            "count": len(frame),
            "series": frame.astype(object).where(pd.notna(frame), None).to_dict(orient="records"),
        }})


class ModelReadinessView(APIView):
    """Expose exact-series training readiness without modifying any artifacts."""

    authentication_classes = []
    permission_classes = []

    def get(self, request):
        if request.query_params:
            return _error_response(
                "invalid_query", "This endpoint does not accept query parameters.",
                status.HTTP_400_BAD_REQUEST,
            )
        try:
            frame, summary = build_model_readiness_report(
                processed_dir=settings.ML_ENGINE_PROCESSED_DIR,
                registry_path=settings.ML_ENGINE_REGISTRY_PATH,
            )
        except (ModelReadinessTrackingError, DataRefreshMonitoringError, OSError, ValueError):
            logger.exception("Could not build model readiness data.")
            return _error_response(
                "model_readiness_unavailable", "Model readiness data is temporarily unavailable.",
                status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        records = frame.astype(object).where(pd.notna(frame), None).to_dict(orient="records")
        return Response({"success": True, "data": {
            "as_of_date": summary["as_of_date"],
            "freshness_threshold_days": summary["freshness_threshold_days"],
            "minimum_rows_per_split": summary["minimum_rows_per_split"],
            "summary": {
                key: summary[key] for key in (
                    "series_count", "horizon_records", "fresh_series", "stale_series",
                    "eligible_for_experimental_evaluation", "already_in_production_registry",
                    "not_yet_eligible", "readiness_status_counts",
                )
            },
            "series": records,
        }})


class ResearchProgressView(APIView):
    """Read-only access to fixed, curated research summary artifacts."""

    authentication_classes = []
    permission_classes = []
    http_method_names = ["get", "head", "options"]

    def get(self, request):
        return Response({"success": True, "data": build_research_progress()})


class ResearchReadinessView(APIView):
    """Read-only evidence assessment from a fixed set of research artifacts."""

    authentication_classes = []
    permission_classes = []
    http_method_names = ["get", "head", "options"]

    def get(self, request):
        return Response({"success": True, "data": build_research_readiness()})


class ResearchObservationsView(APIView):
    """Paginated read-only observations from the fixed district research allowlist."""

    authentication_classes = []
    permission_classes = []
    http_method_names = ["get", "head", "options"]
    allowed_parameters = frozenset(("district", "commodity", "market", "variety", "start_date", "end_date", "page", "page_size"))

    def get(self, request):
        unexpected = sorted(set(request.query_params) - self.allowed_parameters)
        if unexpected:
            return _error_response("invalid_query", f"Unsupported query parameter(s): {', '.join(unexpected)}.", status.HTTP_400_BAD_REQUEST)
        request_serializer = DistrictExplorerRequestSerializer(data=request.query_params)
        if not request_serializer.is_valid():
            return _error_response("invalid_query", "Observation explorer filters are invalid.", status.HTTP_400_BAD_REQUEST, request_serializer.errors)
        values = request_serializer.validated_data
        district = values.get("district")
        if district is None and any(key in values for key in ("commodity", "market", "variety", "start_date", "end_date")):
            return _error_response("invalid_query", "Select a district before applying observation filters.", status.HTTP_400_BAD_REQUEST)
        start_date, end_date = values.get("start_date"), values.get("end_date")
        if start_date and end_date and start_date > end_date:
            return _error_response("invalid_date_range", "start_date must be on or before end_date.", status.HTTP_400_BAD_REQUEST)
        try:
            result = build_observation_explorer(
                district=district, commodity=values.get("commodity"), market=values.get("market"),
                variety=values.get("variety"), start_date=start_date, end_date=end_date,
                page=values.get("page", 1), page_size=values.get("page_size", 50),
            )
        except (ResearchArtifactError, OSError, UnicodeError, json.JSONDecodeError):
            logger.exception("Could not load approved research observations.")
            return _error_response("research_observations_unavailable", "Approved district observations are temporarily unavailable.", status.HTTP_503_SERVICE_UNAVAILABLE)
        except ValueError as error:
            return _error_response("invalid_filter", str(error), status.HTTP_400_BAD_REQUEST)
        response_serializer = DistrictExplorerSerializer(data=result)
        if not response_serializer.is_valid():
            logger.error("Approved research observations failed response validation: %s", response_serializer.errors)
            return _error_response("research_observations_unavailable", "Approved district observations could not be validated.", status.HTTP_503_SERVICE_UNAVAILABLE)
        return Response({"success": True, "data": response_serializer.validated_data})
