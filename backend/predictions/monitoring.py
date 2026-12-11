"""Forecast persistence, exact-observation reconciliation, and metric queries."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone as dt_timezone
from decimal import Decimal, InvalidOperation
import logging
import math
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from django.db import transaction
from django.db.models import Avg, Count, Q
from django.utils import timezone

from .models import ForecastRecord

logger = logging.getLogger(__name__)


def _decimal(value: Any) -> Decimal:
    result = Decimal(str(value))
    if not result.is_finite():
        raise InvalidOperation("Price must be finite.")
    return result


def record_successful_forecast(prediction: dict[str, Any]) -> ForecastRecord:
    """Persist one successful API prediction request as a distinct event."""
    horizon = int(prediction["horizon_days"])
    if horizon not in (1, 7):
        raise ValueError("Only supported 1-day and 7-day forecasts can be monitored.")
    last_observed_date = date.fromisoformat(str(prediction["last_observed_date"]))
    target_date = last_observed_date + timedelta(days=horizon)
    predicted_price = _decimal(prediction["predicted_price"])
    last_observed_price = _decimal(prediction["last_observed_price"])
    if predicted_price <= 0 or last_observed_price <= 0:
        raise ValueError("Only positive successful prices can be monitored.")
    freshness = str(prediction.get("data_freshness_status") or "unknown").casefold()
    if freshness not in {"fresh", "stale"}:
        freshness = "unknown"
    # A target date already in the past when requested cannot be honestly
    # evaluated as a future forecast. Today's target remains pending so a later
    # same-day arrival can still be matched if it is newly ingested.
    status = (
        ForecastRecord.EvaluationStatus.NOT_EVALUABLE
        if target_date < timezone.localdate()
        else ForecastRecord.EvaluationStatus.PENDING
    )
    baseline = last_observed_price  # Previous-observation persistence strategy.
    return ForecastRecord.objects.create(
        commodity=str(prediction["commodity"]).casefold(),
        market=str(prediction["market"]),
        variety=str(prediction["variety"]),
        horizon_days=horizon,
        target_date=target_date,
        last_observed_date=last_observed_date,
        last_observed_price=last_observed_price,
        predicted_price=predicted_price,
        model_type=str(prediction["model_type"]).casefold(),
        model_version=str(prediction["model_version"]),
        baseline_predicted_price=baseline,
        freshness_status=freshness,
        evaluation_status=status,
    )


def _error_values(actual: Decimal, predicted: Decimal) -> tuple[Decimal, Decimal | None, Decimal]:
    absolute = abs(actual - predicted)
    squared = absolute * absolute
    percentage = (absolute / abs(actual) * Decimal("100")) if actual != 0 else None
    return absolute, percentage, squared


def _parse_available_at(value: str | datetime) -> datetime:
    result = datetime.fromisoformat(value) if isinstance(value, str) else value
    if timezone.is_naive(result):
        result = timezone.make_aware(result, dt_timezone.utc)
    return result


def evaluate_new_observations(
    added_observations: Iterable[dict[str, Any]],
    available_at: str | datetime,
    processed_dir: Path,
) -> dict[str, int]:
    """Evaluate pending forecasts only against keys newly published after them.

    The refresh pipeline supplies only genuinely new observation keys and the
    time at which the atomic CSV publication completed. Existing historical
    rows are deliberately not scanned as potential actuals.
    """
    available_time = _parse_available_at(available_at)
    checked = evaluated = missing = invalid = 0
    rows_by_crop: dict[str, pd.DataFrame] = {}
    for key in added_observations:
        crop = str(key.get("commodity", "")).strip().casefold()
        market = str(key.get("market", ""))
        variety = str(key.get("variety", ""))
        try:
            target_date = date.fromisoformat(str(key.get("date", "")))
        except ValueError:
            invalid += 1
            continue
        if not crop or not market or not variety:
            invalid += 1
            continue
        if crop not in rows_by_crop:
            path = Path(processed_dir) / f"mandi_prices_{crop}_cleaned.csv"
            try:
                frame = pd.read_csv(path, encoding="utf-8-sig")
                frame["Arrival_Date"] = pd.to_datetime(frame["Arrival_Date"], errors="coerce").dt.date
                frame["Modal_Price"] = pd.to_numeric(frame["Modal_Price"], errors="coerce")
                rows_by_crop[crop] = frame
            except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError, KeyError) as exc:
                logger.error("Could not read refreshed actual prices for %s: %s", crop, exc)
                invalid += 1
                rows_by_crop[crop] = pd.DataFrame()
        frame = rows_by_crop[crop]
        if frame.empty:
            missing += 1
            continue
        actual_rows = frame.loc[
            frame["Arrival_Date"].eq(target_date)
            & frame["Commodity"].astype("string").str.strip().str.casefold().eq(crop)
            & frame["Market"].astype("string").eq(market)
            & frame["Variety"].astype("string").eq(variety)
        ]
        if len(actual_rows) != 1:
            missing += 1
            if len(actual_rows) > 1:
                logger.warning("Skipping non-unique actual observation key %s/%s/%s/%s", crop, market, variety, target_date)
            continue
        try:
            actual = _decimal(actual_rows.iloc[0]["Modal_Price"])
        except (InvalidOperation, ValueError, TypeError):
            invalid += 1
            continue
        if actual < 0:
            invalid += 1
            continue

        checked += 1
        candidates = ForecastRecord.objects.filter(
            commodity__iexact=crop,
            market=market,
            variety=variety,
            target_date=target_date,
            last_observed_date__lt=target_date,
            evaluation_status=ForecastRecord.EvaluationStatus.PENDING,
            prediction_created_at__lt=available_time,
        )
        # Dates are exact and labels compare exactly; no nearby-date fallback.
        for forecast_id in candidates.values_list("id", flat=True).iterator():
            with transaction.atomic():
                forecast = ForecastRecord.objects.select_for_update().filter(
                    id=forecast_id,
                    evaluation_status=ForecastRecord.EvaluationStatus.PENDING,
                ).first()
                if forecast is None:
                    continue
                absolute, percentage, squared = _error_values(actual, forecast.predicted_price)
                forecast.actual_price = actual
                forecast.absolute_error = absolute
                forecast.absolute_percentage_error = percentage
                forecast.squared_error = squared
                if forecast.baseline_predicted_price is not None:
                    base_abs, base_pct, base_squared = _error_values(actual, forecast.baseline_predicted_price)
                    forecast.baseline_absolute_error = base_abs
                    forecast.baseline_absolute_percentage_error = base_pct
                    forecast.baseline_squared_error = base_squared
                forecast.evaluation_status = ForecastRecord.EvaluationStatus.EVALUATED
                forecast.evaluated_at = timezone.now()
                forecast.save(update_fields=(
                    "actual_price", "absolute_error", "absolute_percentage_error", "squared_error",
                    "baseline_absolute_error", "baseline_absolute_percentage_error", "baseline_squared_error",
                    "evaluation_status", "evaluated_at",
                ))
                evaluated += 1
    return {"observation_keys_checked": checked, "forecasts_evaluated": evaluated,
            "unmatched_observations": missing, "invalid_observations": invalid}


def filtered_forecasts(filters: dict[str, Any]):
    query = ForecastRecord.objects.all()
    if filters.get("commodity"):
        query = query.filter(commodity__iexact=filters["commodity"])
    if filters.get("market"):
        query = query.filter(market=filters["market"])
    if filters.get("variety"):
        query = query.filter(variety=filters["variety"])
    if filters.get("horizon_days") is not None:
        query = query.filter(horizon_days=filters["horizon_days"])
    if filters.get("model_type"):
        query = query.filter(model_type__iexact=filters["model_type"])
    if filters.get("start_date"):
        query = query.filter(target_date__gte=filters["start_date"])
    if filters.get("end_date"):
        query = query.filter(target_date__lte=filters["end_date"])
    return query


def monitoring_summary(query) -> dict[str, int]:
    counts = query.aggregate(
        total=Count("id"),
        evaluated=Count("id", filter=Q(evaluation_status=ForecastRecord.EvaluationStatus.EVALUATED)),
        pending=Count("id", filter=Q(evaluation_status=ForecastRecord.EvaluationStatus.PENDING)),
        not_evaluable=Count("id", filter=Q(evaluation_status=ForecastRecord.EvaluationStatus.NOT_EVALUABLE)),
    )
    return {key: int(value or 0) for key, value in counts.items()}


def monitoring_metrics(query) -> list[dict[str, Any]]:
    grouped = query.filter(evaluation_status=ForecastRecord.EvaluationStatus.EVALUATED).values(
        "commodity", "market", "variety", "horizon_days", "model_type", "model_version",
    ).annotate(
        evaluated_forecasts=Count("id"),
        mae=Avg("absolute_error"),
        mean_squared_error=Avg("squared_error"),
        mape=Avg("absolute_percentage_error"),
        baseline_evaluated_forecasts=Count("id", filter=Q(baseline_absolute_error__isnull=False)),
        baseline_mae=Avg("baseline_absolute_error"),
        baseline_mean_squared_error=Avg("baseline_squared_error"),
        baseline_mape=Avg("baseline_absolute_percentage_error"),
    ).order_by("commodity", "horizon_days", "market", "variety", "model_type", "model_version")
    results = []
    for row in grouped:
        mse = float(row["mean_squared_error"]) if row["mean_squared_error"] is not None else None
        baseline_mse = float(row["baseline_mean_squared_error"]) if row["baseline_mean_squared_error"] is not None else None
        comparison = None
        if row["baseline_evaluated_forecasts"]:
            comparison = {
                "evaluated_forecasts": int(row["baseline_evaluated_forecasts"]),
                "mae": float(row["baseline_mae"]) if row["baseline_mae"] is not None else None,
                "rmse": math.sqrt(baseline_mse) if baseline_mse is not None else None,
                "mape": float(row["baseline_mape"]) if row["baseline_mape"] is not None else None,
            }
        results.append({
            "commodity": row["commodity"], "market": row["market"], "variety": row["variety"],
            "horizon_days": row["horizon_days"], "model_type": row["model_type"],
            "model_version": row["model_version"], "evaluated_forecasts": int(row["evaluated_forecasts"]),
            "mae": float(row["mae"]) if row["mae"] is not None else None,
            "rmse": math.sqrt(mse) if mse is not None else None,
            "mape": float(row["mape"]) if row["mape"] is not None else None,
            "baseline_comparison": comparison,
        })
    return results
