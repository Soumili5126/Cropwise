"""Environment-backed settings for the data.gov.in client."""

from dataclasses import dataclass
import os
from dotenv import load_dotenv

from .exceptions import DataGovAPIError

RESOURCE_ID = "35985678-0d79-46b4-9ed6-6f13308a1d24"
DEFAULT_ENDPOINT = "https://www.data.gov.in/backend/dataapi/v1/resource/{resource_id}"


@dataclass(frozen=True)
class APIConfig:
    """Settings needed to call the OGD API; credentials are never logged."""

    api_key: str
    endpoint: str = DEFAULT_ENDPOINT
    resource_id: str = RESOURCE_ID
    timeout_seconds: float = 30
    page_size: int = 100
    max_retries: int = 3
    filter_names: dict[str, str] | None = None

    def __post_init__(self) -> None:
        if not self.api_key.strip():
            raise ValueError("api_key must not be empty")
        if self.timeout_seconds <= 0 or self.page_size <= 0 or self.max_retries < 0:
            raise ValueError("timeout/page size must be positive and retries non-negative")

    @classmethod
    def from_env(cls) -> "APIConfig":
        """Load settings; fail clearly if no key is configured."""
        load_dotenv()
        key = os.getenv("DATA_GOV_IN_API_KEY", "")
        if not key:
            raise DataGovAPIError("Set DATA_GOV_IN_API_KEY before collecting data.")
        return cls(
            api_key=key,
            endpoint=os.getenv("DATA_GOV_IN_ENDPOINT", DEFAULT_ENDPOINT),
            resource_id=os.getenv("DATA_GOV_IN_RESOURCE_ID", RESOURCE_ID),
            timeout_seconds=float(os.getenv("DATA_GOV_IN_TIMEOUT_SECONDS", "30")),
            page_size=int(os.getenv("DATA_GOV_IN_PAGE_SIZE", "100")),
            max_retries=int(os.getenv("DATA_GOV_IN_MAX_RETRIES", "3")),
            filter_names={
                "state": os.getenv("DATA_GOV_IN_FILTER_STATE", "State"),
                "district": os.getenv("DATA_GOV_IN_FILTER_DISTRICT", "District"),
                "commodity": os.getenv("DATA_GOV_IN_FILTER_COMMODITY", "Commodity"),
                "arrival_date": os.getenv("DATA_GOV_IN_FILTER_ARRIVAL_DATE", "Arrival_Date"),
            },
        )

    @property
    def resolved_endpoint(self) -> str:
        """Return configured endpoint with the resource placeholder filled."""
        return self.endpoint.format(resource_id=self.resource_id)
