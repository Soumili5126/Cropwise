"""Exceptions raised while requesting and validating source data."""


class DataGovAPIError(Exception):
    """A request to data.gov.in failed or returned an invalid response."""


class InvalidResponseError(DataGovAPIError):
    """The API response was not valid JSON in the expected records format."""


class AuthenticationError(DataGovAPIError):
    """The API rejected the configured credentials."""
