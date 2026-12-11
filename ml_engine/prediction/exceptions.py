"""Domain exceptions raised by the prediction engine."""


class PredictionError(Exception):
    """Base class for an unavailable or invalid prediction request."""


class RegistryError(PredictionError):
    """The model registry is missing, invalid, or has no matching entry."""


class UnsupportedCommodityError(PredictionError):
    """The registry does not support the requested commodity."""


class UnsupportedHorizonError(PredictionError):
    """The registry does not support the requested forecast horizon."""


class UnknownMarketError(PredictionError):
    """The requested market is absent from the commodity history."""


class UnknownVarietyError(PredictionError):
    """The requested variety is absent from the requested market history."""


class NoHistoricalObservationsError(PredictionError):
    """No usable observations exist for the request."""


class MissingModelArtifactError(PredictionError):
    """The registry references an unavailable model artifact."""


class MissingFeaturesError(PredictionError):
    """Required source or model feature columns are unavailable."""


class InvalidPriceError(PredictionError):
    """An observed or predicted price is invalid or non-positive."""


class InsufficientHistoryError(PredictionError):
    """The requested strategy needs more historical observations."""


class ModelLoadError(PredictionError):
    """A present model artifact could not be loaded or run."""
