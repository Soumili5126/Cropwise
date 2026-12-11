"""Offline tests for data.gov.in API collection."""

import csv
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

from ml_engine.data_collection.api_client import DataGovAPIClient
from ml_engine.data_collection.config import APIConfig
from ml_engine.data_collection.exceptions import (
    AuthenticationError, DataGovAPIError, InvalidResponseError,
)
from ml_engine.data_collection.fetch_mandi_data import collect, deduplicate_records, main


def config(**kwargs):
    return APIConfig(api_key="test-secret", max_retries=kwargs.pop("max_retries", 1), **kwargs)


def response(payload, status=200):
    result = Mock()
    result.status_code = status
    result.ok = status < 400
    result.headers = {}
    result.json.return_value = payload
    return result


def test_request_construction_includes_filters():
    client = DataGovAPIClient(config(filter_names={
        "state": "State", "district": "District", "commodity": "Commodity",
        "arrival_date": "Arrival_Date",
    }))
    params = client.build_params(20, 5, {
        "state": "West Bengal", "district": "Hooghly", "commodity": "Potato",
        "arrival_date": "2025-01-02",
    })
    assert params["offset"] == 20 and params["limit"] == 5
    assert params["filters[State]"] == "West Bengal"
    assert params["filters[District]"] == "Hooghly"
    assert params["filters[Commodity]"] == "Potato"
    assert params["filters[Arrival_Date]"] == "2025-01-02"
    assert params["api-key"] == "test-secret"


def test_verified_endpoint_headers_and_response_metadata():
    session = Mock()
    session.get.return_value = response({
        "status": "ok", "total": 5901, "count": 1, "limit": 1,
        "offset": 0, "records": [{"Commodity": "Potato"}],
    })
    client = DataGovAPIClient(config(), session)
    payload = client.fetch_page(0, 1, {
        "state": "West Bengal", "district": "Kolkata", "commodity": "Potato",
    })
    request = session.get.call_args
    assert request.args[0] == (
        "https://www.data.gov.in/backend/dataapi/v1/resource/"
        "35985678-0d79-46b4-9ed6-6f13308a1d24"
    )
    assert request.kwargs["headers"] == {
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://www.data.gov.in/",
        "User-Agent": "Mozilla/5.0",
    }
    assert request.kwargs["params"]["filters[State]"] == "West Bengal"
    assert request.kwargs["params"]["filters[District]"] == "Kolkata"
    assert request.kwargs["params"]["filters[Commodity]"] == "Potato"
    assert payload["total"] == 5901


def test_integer_metadata_is_accepted():
    records = [{"Commodity": "Potato", "Modal_Price": "1234"}]
    payload = DataGovAPIClient._validate_payload({
        "total": 5901, "count": 1, "limit": 100, "offset": 0,
        "records": records,
    })
    assert [payload[key] for key in ("total", "count", "limit", "offset")] == [5901, 1, 100, 0]
    assert payload["records"] is records
    assert records == [{"Commodity": "Potato", "Modal_Price": "1234"}]


def test_numeric_string_metadata_is_normalized():
    payload = DataGovAPIClient._validate_payload({
        "total": "5901", "count": "01", "limit": "100", "offset": "0",
        "records": [{"Modal_Price": "1234"}],
    })
    assert [payload[key] for key in ("total", "count", "limit", "offset")] == [5901, 1, 100, 0]
    assert payload["records"] == [{"Modal_Price": "1234"}]


@pytest.mark.parametrize("bad_value", [-1, "-1", "1.5", "many", 1.5, None])
@pytest.mark.parametrize("field", ["total", "count", "limit", "offset"])
def test_invalid_metadata_values_are_rejected(field, bad_value):
    with pytest.raises(InvalidResponseError, match=field):
        DataGovAPIClient._validate_payload({field: bad_value, "records": []})


@pytest.mark.parametrize("field", ["total", "count", "limit", "offset"])
def test_boolean_metadata_values_are_rejected(field):
    with pytest.raises(InvalidResponseError, match=field):
        DataGovAPIClient._validate_payload({field: True, "records": []})


def test_pagination_and_empty_terminal_page():
    session = Mock()
    session.get.side_effect = [response({"records": [{"id": 1}, {"id": 2}]}), response({"records": []})]
    pages = list(DataGovAPIClient(config(), session).iter_pages(page_size=2))
    assert [len(p["records"]) for p in pages] == [2, 0]
    assert [call.kwargs["params"]["offset"] for call in session.get.call_args_list] == [0, 2]


def test_filter_parameters_passed_to_request():
    session = Mock()
    session.get.return_value = response({"records": []})
    DataGovAPIClient(config(), session).fetch_page(0, 10, {"commodity": "Onion"})
    assert session.get.call_args.kwargs["params"]["filters[Commodity]"] == "Onion"


def test_authentication_error():
    session = Mock()
    session.get.return_value = response({}, status=401)
    with pytest.raises(AuthenticationError):
        DataGovAPIClient(config(), session).fetch_page(0, 10)


def test_missing_key_fails_clearly(monkeypatch):
    from ml_engine.data_collection.config import APIConfig
    monkeypatch.delenv("DATA_GOV_IN_API_KEY", raising=False)
    monkeypatch.setattr("ml_engine.data_collection.config.load_dotenv", lambda: False)
    with pytest.raises(DataGovAPIError, match="DATA_GOV_IN_API_KEY"):
        APIConfig.from_env()


def test_unverified_date_range_rejected_before_configuration(monkeypatch):
    monkeypatch.delenv("DATA_GOV_IN_API_KEY", raising=False)
    with pytest.raises(SystemExit) as error:
        main(["--commodity", "Potato", "--start-date", "2025-01-01"])
    assert error.value.code == 2


def test_retries_temporary_failure(monkeypatch):
    monkeypatch.setattr("ml_engine.data_collection.api_client.time.sleep", lambda _: None)
    session = Mock()
    session.get.side_effect = [response({}, status=429), response({"records": []})]
    assert DataGovAPIClient(config(), session).fetch_page(0, 10)["records"] == []
    assert session.get.call_count == 2


def test_retries_timeout(monkeypatch):
    monkeypatch.setattr("ml_engine.data_collection.api_client.time.sleep", lambda _: None)
    session = Mock()
    session.get.side_effect = [requests.Timeout(), response({"records": []})]
    client = DataGovAPIClient(config(), session)
    assert client.fetch_page(0, 10)["records"] == []
    assert session.get.call_count == 2


def test_final_connection_error_does_not_expose_api_key_or_request_url(caplog):
    session = Mock()
    session.get.side_effect = requests.ConnectionError(
        "failed https://example.invalid/?api-key=test-secret"
    )
    client = DataGovAPIClient(config(max_retries=0), session)
    with pytest.raises(DataGovAPIError) as caught:
        client.fetch_page(0, 10)
    assert str(caught.value) == "API request failed after retries."
    assert caught.value.__suppress_context__
    assert "test-secret" not in caplog.text
    assert "example.invalid" not in caplog.text


def test_invalid_json_and_shape():
    session = Mock()
    invalid = response({})
    invalid.json.side_effect = ValueError("bad json")
    session.get.return_value = invalid
    with pytest.raises(InvalidResponseError):
        DataGovAPIClient(config(), session).fetch_page(0, 10)
    session.get.return_value = response({"status": "error", "records": []})
    with pytest.raises(DataGovAPIError):
        DataGovAPIClient(config(), session).fetch_page(0, 10)
    session.get.return_value = response({"unexpected": []})
    with pytest.raises(InvalidResponseError):
        DataGovAPIClient(config(), session).fetch_page(0, 10)


def test_empty_response_is_valid():
    session = Mock()
    session.get.return_value = response({"records": []})
    assert DataGovAPIClient(config(), session).fetch_page(0, 10)["records"] == []


def test_duplicate_records_removed():
    assert deduplicate_records([{"x": 1}, {"x": 1}, {"x": 2}]) == [{"x": 1}, {"x": 2}]


def test_collect_preserves_json_and_exports_csv(tmp_path: Path):
    session = Mock()
    session.get.return_value = response({"records": [
        {"Market": "A", "Modal_Price": "50"},
        {"Market": "A", "Modal_Price": "50"},
    ], "total": 2})
    json_path, csv_path, count = collect(
        DataGovAPIClient(config(), session), "Potato", output_dir=tmp_path, page_size=10
    )
    assert count == 1
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(saved["pages"]) == 1 and len(saved["pages"][0]["records"]) == 2
    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        assert list(csv.DictReader(file)) == [{"Market": "A", "Modal_Price": "50"}]


def test_collect_empty_writes_valid_files(tmp_path: Path):
    session = Mock()
    session.get.return_value = response({"records": []})
    json_path, csv_path, count = collect(
        DataGovAPIClient(config(), session), "Onion", output_dir=tmp_path
    )
    assert count == 0 and json.loads(json_path.read_text())["pages"][0]["records"] == []
    assert csv_path.exists() and csv_path.read_text(encoding="utf-8-sig") == ""


def test_page_limit_prevents_unbounded_pagination():
    session = Mock()
    session.get.return_value = response({"records": [{"x": 1}]})
    with pytest.raises(DataGovAPIError, match="safety limit"):
        list(DataGovAPIClient(config(), session).iter_pages(page_size=1, max_pages=1))
