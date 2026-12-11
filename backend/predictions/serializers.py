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
