"""Configuration for prediction data freshness checks."""

from __future__ import annotations

import os

DEFAULT_MAX_STALENESS_DAYS = 30
MAX_STALENESS_ENV_VAR = "CROP_PRICE_MAX_STALENESS_DAYS"


def configured_max_staleness_days() -> int:
    """Return the configured freshness limit (30 days by default)."""
    raw_value = os.getenv(MAX_STALENESS_ENV_VAR)
    if raw_value is None:
        return DEFAULT_MAX_STALENESS_DAYS
    try:
        days = int(raw_value)
    except ValueError as error:
        raise ValueError(f"{MAX_STALENESS_ENV_VAR} must be a non-negative integer.") from error
    if days < 0:
        raise ValueError(f"{MAX_STALENESS_ENV_VAR} must be a non-negative integer.")
    return days
