"""Persistent forecast events and their exact-date evaluation results."""
import uuid

from django.db import models


class ForecastRecord(models.Model):
    """One successful prediction request; repeated requests remain distinct events."""

    class EvaluationStatus(models.TextChoices):
        PENDING = "pending", "Pending"
        EVALUATED = "evaluated", "Evaluated"
        NOT_EVALUABLE = "not_evaluable", "Not evaluable"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    commodity = models.CharField(max_length=32, db_index=True)
    market = models.CharField(max_length=300)
    variety = models.CharField(max_length=200)
    horizon_days = models.PositiveSmallIntegerField(choices=((1, "1 day"), (7, "7 days")))
    prediction_created_at = models.DateTimeField(auto_now_add=True, db_index=True)
    target_date = models.DateField(db_index=True)
    last_observed_date = models.DateField()
    last_observed_price = models.DecimalField(max_digits=16, decimal_places=4)
    predicted_price = models.DecimalField(max_digits=16, decimal_places=4)
    model_type = models.CharField(max_length=32, db_index=True)
    model_version = models.CharField(max_length=100)
    baseline_predicted_price = models.DecimalField(max_digits=16, decimal_places=4, null=True, blank=True)
    freshness_status = models.CharField(max_length=16)
    evaluation_status = models.CharField(
        max_length=16, choices=EvaluationStatus.choices,
        default=EvaluationStatus.PENDING, db_index=True,
    )
    actual_price = models.DecimalField(max_digits=16, decimal_places=4, null=True, blank=True)
    absolute_error = models.DecimalField(max_digits=16, decimal_places=4, null=True, blank=True)
    absolute_percentage_error = models.DecimalField(max_digits=12, decimal_places=6, null=True, blank=True)
    squared_error = models.DecimalField(max_digits=32, decimal_places=4, null=True, blank=True)
    baseline_absolute_error = models.DecimalField(max_digits=16, decimal_places=4, null=True, blank=True)
    baseline_absolute_percentage_error = models.DecimalField(max_digits=12, decimal_places=6, null=True, blank=True)
    baseline_squared_error = models.DecimalField(max_digits=32, decimal_places=4, null=True, blank=True)
    evaluated_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        indexes = [
            models.Index(fields=("commodity", "market", "variety", "target_date"), name="forecast_exact_target_idx"),
            models.Index(fields=("evaluation_status", "target_date"), name="forecast_pending_target_idx"),
            models.Index(fields=("horizon_days", "model_type", "model_version"), name="forecast_model_group_idx"),
        ]

    def __str__(self) -> str:
        return (
            f"{self.commodity}/{self.market}/{self.variety} +{self.horizon_days}d "
            f"target {self.target_date} ({self.evaluation_status})"
        )
