# Historical mandi price API

The endpoint returns observations from the existing cleaned crop CSVs. It does not derive or interpolate dates and does not include a prediction in the historical series.

## Request

```http
GET /api/prices/history/?commodity=potato&market=Bara%20Bazar%20(Posta%20Bazar)&variety=Jyoti&start_date=2026-01-01&end_date=2026-11-26
```

Required query parameters:

- `commodity`: a crop supported by the model registry.
- `market`: the exact cleaned-data market label.
- `variety`: the exact variety label within that market.

Optional date parameters:

- `start_date`: inclusive lower bound in `YYYY-MM-DD` form.
- `end_date`: inclusive upper bound in `YYYY-MM-DD` form.

When omitted, a date bound is unbounded. Dates must be real calendar dates, and `start_date` must not be after `end_date`. Unknown query parameters are rejected. Query values are URL-encoded by clients such as Axios.

## Response

Successful responses use the existing API envelope:

```json
{
  "success": true,
  "data": {
    "commodity": "potato",
    "market": "Bara Bazar (Posta Bazar)",
    "variety": "Jyoti",
    "price_unit": "INR/quintal",
    "total_records": 0,
    "requested_date_range": {
      "start_date": "2026-01-01",
      "end_date": "2026-11-26"
    },
    "latest_observation_date": null,
    "records": []
  }
}
```

This date range currently has no observations for the selected non-APMC potato series, so the example accurately shows the empty result. When records exist, each contains `date`, `modal_price`, `min_price`, `max_price`, `commodity`, `market`, `variety`, and `price_unit`. API responses contain values read from the configured cleaned CSV. `records` are sorted by date ascending and contain only actual source observations. `latest_observation_date` is the latest date in the filtered result, or `null` when no observations match the requested date range. `requested_date_range` echoes the parsed bounds; an omitted bound is `null`.

Market and variety matching is exact. For example, `Bara Bazar (Posta Bazar)` and `Bara Bazar (Posta Bazar) APMC` are separate series. A known series with no observations in the requested period returns HTTP 200 with `total_records: 0`, an empty `records` array, and a `null` latest date. The API does not add missing calendar dates or prices.

## Errors

Errors retain the standard response envelope:

```json
{
  "success": false,
  "error": {
    "code": "invalid_date",
    "message": "start_date is not a valid calendar date.",
    "details": null
  }
}
```

- `400`: missing required parameters, unsupported query parameters, malformed dates, invalid calendar dates, or a reversed date range.
- `400`: unsupported commodity.
- `404`: unknown market or variety for the requested crop.
- `503`: cleaned history is unavailable or malformed for this endpoint.

## Data source and limitations

The route reads `datasets/processed/mandi_prices_<commodity>_cleaned.csv`, or the directory configured by `ML_ENGINE_PROCESSED_DIR`. The endpoint does not read raw, feature, or training CSVs and does not modify any data file. Rows with malformed dates or non-finite price values are excluded rather than guessed.

The endpoint is a historical observation API. Model predictions remain available only through `POST /api/predictions/` and are never inserted into the observation records.

## Dashboard integration

The React `PriceHistory` component requests this endpoint for the selected crop/market/variety and selected date range. It charts modal, minimum, and maximum observations. The forecast stays in a separate result card and is not connected to the historical lines.

Run the backend tests with:

```bash
./.venv/bin/python backend/manage.py test predictions
```

Run the frontend tests with:

```bash
cd frontend
npm test
```
