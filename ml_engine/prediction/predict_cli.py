"""Command line interface for local crop price predictions."""

from __future__ import annotations

import argparse
import json

from .exceptions import PredictionError
from .prediction_service import PredictionService


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commodity", required=True)
    parser.add_argument("--market", required=True)
    parser.add_argument("--variety", required=True)
    parser.add_argument("--horizon", "--horizon-days", dest="horizon_days", type=int, required=True)
    parser.add_argument(
        "--max-staleness-days", type=int, default=None,
        help="Override the configured maximum age for the latest observation.",
    )
    args = parser.parse_args(argv)
    try:
        response = PredictionService(max_staleness_days=args.max_staleness_days).predict(
            args.commodity, args.market, args.variety, args.horizon_days,
        )
    except PredictionError as error:
        print(json.dumps({"status": "error", "error_type": type(error).__name__, "message": str(error)}, indent=2))
        return 2
    print(json.dumps(response, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
