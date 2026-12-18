"""Prediction API routes."""

from django.urls import path

from .views import (
    CommoditiesView, DataMonitoringSummaryView, DataRefreshHistoryView, DistrictAvailabilityView, HealthView, MarketFreshnessView, ModelReadinessView,
    MarketsView, MonitoringMetricsView, MonitoringSummaryView,
    PredictionView, PriceHistoryView, ResearchObservationsView, ResearchProgressView, ResearchReadinessView, VarietiesView,
)

urlpatterns = [
    path("health/", HealthView.as_view(), name="health"),
    path("district-availability/", DistrictAvailabilityView.as_view(), name="district-availability"),
    path("commodities/", CommoditiesView.as_view(), name="commodities"),
    path("markets/", MarketsView.as_view(), name="markets"),
    path("varieties/", VarietiesView.as_view(), name="varieties"),
    path("predictions/", PredictionView.as_view(), name="predictions"),
    path("prices/history/", PriceHistoryView.as_view(), name="price-history"),
    path("monitoring/summary/", MonitoringSummaryView.as_view(), name="monitoring-summary"),
    path("monitoring/metrics/", MonitoringMetricsView.as_view(), name="monitoring-metrics"),
    path("data-monitoring/summary/", DataMonitoringSummaryView.as_view(), name="data-monitoring-summary"),
    path("data-monitoring/refresh-history/", DataRefreshHistoryView.as_view(), name="data-refresh-history"),
    path("data-monitoring/market-freshness/", MarketFreshnessView.as_view(), name="market-freshness"),
    path("data-monitoring/model-readiness/", ModelReadinessView.as_view(), name="data-model-readiness"),
    path("research/progress/", ResearchProgressView.as_view(), name="research-progress"),
    path("research/readiness/", ResearchReadinessView.as_view(), name="research-readiness"),
    path("research/observations/", ResearchObservationsView.as_view(), name="research-observations"),
]
