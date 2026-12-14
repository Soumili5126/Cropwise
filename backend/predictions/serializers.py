"""Request validation for prediction endpoints."""

from rest_framework import serializers


class PredictionRequestSerializer(serializers.Serializer):
    commodity = serializers.CharField(max_length=100, allow_blank=False, trim_whitespace=True)
    market = serializers.CharField(max_length=300, allow_blank=False, trim_whitespace=True)
    variety = serializers.CharField(max_length=200, allow_blank=False, trim_whitespace=True)
    horizon_days = serializers.IntegerField(min_value=1, max_value=7)

    def validate_horizon_days(self, value):
        if isinstance(self.initial_data.get("horizon_days"), bool) or value not in (1, 7):
            raise serializers.ValidationError("Must be either 1 or 7.")
        return value


class ResearchEligibilitySerializer(serializers.Serializer):
    eligible_count = serializers.IntegerField(min_value=0, allow_null=True)
    reviewed_count = serializers.IntegerField(min_value=0, allow_null=True)


class ResearchPilotSummarySerializer(serializers.Serializer):
    district = serializers.CharField(max_length=80)
    crop = serializers.CharField(max_length=40)
    status = serializers.CharField(max_length=100)
    available = serializers.BooleanField()
    source_retrieval_date = serializers.DateField(allow_null=True)
    unique_observation_count = serializers.IntegerField(min_value=0, allow_null=True)
    exact_market_count = serializers.IntegerField(min_value=0, allow_null=True)
    exact_variety_count = serializers.IntegerField(min_value=0, allow_null=True)
    historical_visualization = ResearchEligibilitySerializer(allow_null=True)
    one_day_research = ResearchEligibilitySerializer(allow_null=True)
    seven_day_research = ResearchEligibilitySerializer(allow_null=True)
    latest_observation_date = serializers.DateField(allow_null=True)
    freshness_status = serializers.ChoiceField(choices=("fresh", "stale", "unknown"))
    days_since_latest_observation = serializers.IntegerField(min_value=0, allow_null=True)
    quality_warnings = serializers.ListField(child=serializers.CharField(max_length=240), max_length=8)
    last_updated_at = serializers.DateTimeField(allow_null=True)


class ResearchBenchmarkSerializer(serializers.Serializer):
    status = serializers.ChoiceField(choices=("completed", "unavailable"))
    analysis_date = serializers.DateField(allow_null=True)
    window_count = serializers.IntegerField(min_value=0, allow_null=True)
    evaluated_series_windows = serializers.IntegerField(min_value=0, allow_null=True)
    selected_series_per_horizon = serializers.DictField(child=serializers.DictField(child=serializers.IntegerField(min_value=0)))
    persistence_mae_win_rates = serializers.ListField(child=serializers.DictField(), max_length=8)
    production_integration = serializers.BooleanField(allow_null=True)
    limitations = serializers.ListField(child=serializers.CharField(max_length=240), max_length=8)


class ResearchMilestoneSerializer(serializers.Serializer):
    id = serializers.CharField(max_length=80)
    label = serializers.CharField(max_length=120)
    date = serializers.DateField(allow_null=True)
    status = serializers.ChoiceField(choices=("complete", "not_started", "unavailable"))


class ResearchProgressSerializer(serializers.Serializer):
    refreshed_at = serializers.DateTimeField()
    refresh_interval_seconds = serializers.IntegerField(min_value=60, max_value=3600)
    pilots = ResearchPilotSummarySerializer(many=True)
    benchmark = ResearchBenchmarkSerializer(allow_null=True)
    milestones = ResearchMilestoneSerializer(many=True)


class ReadinessDimensionSerializer(serializers.Serializer):
    status = serializers.ChoiceField(choices=("not_assessed", "research_only", "data_eligible", "experiment_completed", "requires_more_evidence", "ready_for_production_evaluation", "production_integrated"))
    evidence = serializers.ListField(child=serializers.CharField(max_length=300), max_length=8)
    limitations = serializers.ListField(child=serializers.CharField(max_length=300), max_length=8)


class ResearchSeriesReadinessSerializer(serializers.Serializer):
    market = serializers.CharField(max_length=200)
    variety = serializers.CharField(max_length=120)
    data_freshness = serializers.ChoiceField(choices=("fresh", "stale", "unknown"))
    data_quality = serializers.ChoiceField(choices=("acceptable_with_flags", "acceptable", "requires_review", "unknown"))
    historical_coverage = ReadinessDimensionSerializer()
    reporting_continuity = ReadinessDimensionSerializer()
    forecasting_research_eligibility = serializers.DictField(child=serializers.ChoiceField(choices=("not_assessed", "eligible", "ineligible")))
    out_of_sample_evaluation = ReadinessDimensionSerializer()
    performance_stability = ReadinessDimensionSerializer()
    production_integration = ReadinessDimensionSerializer()
    evaluation_metrics = serializers.ListField(child=serializers.DictField(), max_length=2)
    evidence_references = serializers.ListField(child=serializers.CharField(max_length=180), max_length=8)
    limitations = serializers.ListField(child=serializers.CharField(max_length=300), max_length=8)


class ResearchDistrictReadinessSerializer(serializers.Serializer):
    district = serializers.CharField(max_length=80)
    crop = serializers.CharField(max_length=40)
    assessment_status = serializers.ChoiceField(choices=("not_assessed", "research_only", "data_eligible", "experiment_completed", "requires_more_evidence", "ready_for_production_evaluation", "production_integrated"))
    dimensions = serializers.DictField(child=ReadinessDimensionSerializer())
    series = ResearchSeriesReadinessSerializer(many=True)
    evidence_references = serializers.ListField(child=serializers.CharField(max_length=180), max_length=12)
    limitations = serializers.ListField(child=serializers.CharField(max_length=300), max_length=12)


class ResearchReadinessSerializer(serializers.Serializer):
    assessed_at = serializers.DateTimeField()
    classification_criteria = serializers.ListField(child=serializers.CharField(max_length=300), max_length=12)
    districts = ResearchDistrictReadinessSerializer(many=True)


class DistrictExplorerRequestSerializer(serializers.Serializer):
    district = serializers.ChoiceField(choices=("Nadia", "Hooghly", "Purba Bardhaman"), required=False)
    commodity = serializers.CharField(max_length=100, required=False, allow_blank=False, trim_whitespace=False)
    market = serializers.CharField(max_length=300, required=False, allow_blank=False, trim_whitespace=False)
    variety = serializers.CharField(max_length=200, required=False, allow_blank=False, trim_whitespace=False)
    start_date = serializers.DateField(required=False, input_formats=("%Y-%m-%d",))
    end_date = serializers.DateField(required=False, input_formats=("%Y-%m-%d",))
    page = serializers.IntegerField(required=False, min_value=1, max_value=1_000_000)
    page_size = serializers.IntegerField(required=False, min_value=1, max_value=100)


class ExplorerDistrictSerializer(serializers.Serializer):
    district = serializers.CharField(max_length=80)
    crop = serializers.CharField(max_length=40)
    available = serializers.BooleanField()


class ExplorerObservationSerializer(serializers.Serializer):
    arrival_date = serializers.CharField(allow_null=True, allow_blank=True)
    district = serializers.CharField(allow_null=True, allow_blank=True)
    market = serializers.CharField(allow_null=True, allow_blank=True)
    commodity = serializers.CharField(allow_null=True, allow_blank=True)
    variety = serializers.CharField(allow_null=True, allow_blank=True)
    grade = serializers.CharField(allow_null=True, allow_blank=True)
    min_price = serializers.CharField(allow_null=True, allow_blank=True)
    max_price = serializers.CharField(allow_null=True, allow_blank=True)
    modal_price = serializers.CharField(allow_null=True, allow_blank=True)
    price_unit = serializers.CharField(max_length=40)
    record_type = serializers.ChoiceField(choices=("exact_deduplicated_source_record",))
    conflict_status = serializers.ChoiceField(choices=("conflicted", "conflict_free"))
    conflict_variant_count = serializers.IntegerField(min_value=0)
    series_qualification = serializers.ChoiceField(choices=("historical_visualization_eligible", "historical_visualization_ineligible", "not_assessed"))
    observation_date = serializers.DateField(allow_null=True)


class ExplorerSourceMetadataSerializer(serializers.Serializer):
    source = serializers.CharField(max_length=160)
    resource_id = serializers.CharField(max_length=120, allow_null=True)
    retrieved_at = serializers.CharField(max_length=80, allow_null=True)
    source_filter_district = serializers.CharField(max_length=80, allow_null=True)
    source_filter_commodity = serializers.CharField(max_length=100, allow_null=True)
    price_unit = serializers.CharField(max_length=40)
    display_population = serializers.CharField(max_length=240)
    raw_population = serializers.CharField(max_length=200)


class ExplorerSummarySerializer(serializers.Serializer):
    total_source_records = serializers.IntegerField(min_value=0)
    unique_observations_after_exact_deduplication = serializers.IntegerField(min_value=0)
    conflicting_observation_count = serializers.IntegerField(min_value=0)
    market_count = serializers.IntegerField(min_value=0)
    variety_count = serializers.IntegerField(min_value=0)
    earliest_observation_date = serializers.DateField(allow_null=True)
    latest_observation_date = serializers.DateField(allow_null=True)
    average_modal_price = serializers.FloatField(allow_null=True, min_value=0)
    average_modal_price_observation_count = serializers.IntegerField(min_value=0)
    average_modal_price_population = serializers.CharField(max_length=300)
    price_unit = serializers.CharField(max_length=40)


class ExplorerPaginationSerializer(serializers.Serializer):
    page = serializers.IntegerField(min_value=1)
    page_size = serializers.IntegerField(min_value=1, max_value=100)
    total_records = serializers.IntegerField(min_value=0)
    total_pages = serializers.IntegerField(min_value=0)


class ExplorerChartRecordSerializer(serializers.Serializer):
    date = serializers.DateField()
    modal_price = serializers.FloatField(min_value=0)
    market = serializers.CharField(max_length=300)
    variety = serializers.CharField(max_length=200)


class ExplorerChartSerializer(serializers.Serializer):
    available = serializers.BooleanField()
    reason = serializers.CharField(allow_null=True, max_length=240)
    metric = serializers.CharField(max_length=40)
    price_unit = serializers.CharField(max_length=40)
    records = ExplorerChartRecordSerializer(many=True)


class DistrictExplorerSerializer(serializers.Serializer):
    districts = ExplorerDistrictSerializer(many=True)
    district = serializers.CharField(max_length=80, allow_null=True)
    selected_filters = serializers.DictField(allow_null=True)
    options = serializers.DictField(child=serializers.ListField(child=serializers.CharField(max_length=300)))
    source_metadata = ExplorerSourceMetadataSerializer(allow_null=True)
    summary = ExplorerSummarySerializer(allow_null=True)
    pagination = ExplorerPaginationSerializer()
    observations = ExplorerObservationSerializer(many=True)
    chart = ExplorerChartSerializer()
