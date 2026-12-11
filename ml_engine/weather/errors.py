"""Domain errors for weather collection and validation."""


class WeatherError(Exception):
    """Base error for weather operations."""


class WeatherAPIError(WeatherError):
    """The remote weather service failed or returned an invalid response."""


class WeatherValidationError(WeatherError, ValueError):
    """A location, date range, or weather record is invalid."""
