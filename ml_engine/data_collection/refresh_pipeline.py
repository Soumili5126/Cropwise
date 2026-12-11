"""Incrementally refresh cleaned mandi history and its feature datasets."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
import fcntl
import json
import logging
from pathlib import Path
import re
from typing import Any, Iterator

import pandas as pd

from .atomic_publish import atomic_publish_dataframes
from ml_engine.features.engineer_features import BASE_COLUMNS, engineer_features
from ml_engine.dataset_preparation.prepare_training_data import build_training_dataset
from ml_engine.dataset_preparation.validate_model_readiness import (
    HISTORICAL_FEATURES, _audit_target_alignment, assign_chronological_splits,
    validate_historical_features,
)
from ml_engine.models.train_models import target_column_for
from ml_engine.preprocessing.preprocess_mandi_data import (
    CROPS, GROUP_KEYS, OUTPUT_COLUMNS, PreprocessingError, preprocess_frame,
)
from .api_client import DataGovAPIClient
from .config import APIConfig
from .fetch_mandi_data import DEFAULT_STATE, deduplicate_records, write_exports

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = PROJECT_ROOT / "datasets" / "raw"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"
KEY_COLUMNS = GROUP_KEYS


class RefreshError(RuntimeError):
    """A refresh failed before it could safely publish processed outputs."""


@contextmanager
def refresh_lock(lock_path: Path) -> Iterator[None]:
    """Hold an exclusive process lock to prevent overlapping refresh jobs."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RefreshError("Another mandi data refresh is already running.") from exc
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _date_window(days: int, end_date: date) -> list[date]:
    if isinstance(days, bool) or not isinstance(days, int) or days < 1:
        raise ValueError("days must be a positive integer")
    return [end_date - timedelta(days=offset) for offset in reversed(range(days))]


def fetch_window(
    client: DataGovAPIClient, commodity: str, days: int,
    end_date: date | None = None, state: str = DEFAULT_STATE, district: str = "Kolkata",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch a recent exact-date window, retaining all original API page payloads."""
    pages: list[dict[str, Any]] = []
    for arrival_day in _date_window(days, end_date or date.today()):
        filters = {
            "state": state,
            "district": district,
            "commodity": commodity.title(),
            # The existing data.gov.in client supports exact Arrival_Date filtering.
            "arrival_date": arrival_day.strftime("%d/%m/%Y"),
        }
        pages.extend(client.iter_pages(filters=filters))
    records = [record for page in pages for record in page["records"]]
    return pages, records


def _group_key_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["Arrival_Date"] = pd.to_datetime(result["Arrival_Date"], dayfirst=True, errors="coerce")
    for column in ("Market", "Commodity", "Variety"):
        result[column] = result[column].astype("string").str.strip()
    return result


def merge_observations(existing: pd.DataFrame, incoming: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Replace fetched group keys with complete-window aggregates; retain all others.

    Exact-date requests are fully paginated, so an incoming group is a complete
    aggregate for that observation key. Replacing the key instead of averaging
    aggregates makes rerunning the same window idempotent.
    """
    if incoming.empty:
        return existing[OUTPUT_COLUMNS].copy(), 0
    old = _group_key_frame(existing[OUTPUT_COLUMNS])
    new = _group_key_frame(incoming[OUTPUT_COLUMNS])
    existing_keys = pd.MultiIndex.from_frame(old[KEY_COLUMNS])
    incoming_keys = pd.MultiIndex.from_frame(new[KEY_COLUMNS])
    added = int((~incoming_keys.isin(existing_keys)).sum())
    new_key_set = set(incoming_keys.tolist())
    old_keys = pd.MultiIndex.from_frame(old[KEY_COLUMNS])
    retained = old.loc[[key not in new_key_set for key in old_keys]]
    combined = new.copy() if retained.empty else pd.concat([retained, new], ignore_index=True)
    combined = combined[OUTPUT_COLUMNS].sort_values(
        ["Arrival_Date", "Market", "Commodity", "Variety"], kind="stable"
    ).reset_index(drop=True)
    if combined.duplicated(KEY_COLUMNS).any():
        raise RefreshError("Duplicate observation keys remain after merging cleaned history.")
    return combined, added


def _load_existing(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    try:
        data = pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise RefreshError(f"Could not read existing cleaned dataset {path}: {exc}") from exc
    missing = set(OUTPUT_COLUMNS) - set(data.columns)
    if missing:
        raise RefreshError(f"Existing cleaned dataset {path} is missing columns: {sorted(missing)}")
    data = data[OUTPUT_COLUMNS].copy()
    data["Arrival_Date"] = pd.to_datetime(data["Arrival_Date"], errors="coerce")
    for column in ("Min_Price", "Modal_Price", "Max_Price", "Source_Record_Count"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    if data.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    if data[OUTPUT_COLUMNS].isna().any().any() or data.duplicated(KEY_COLUMNS).any():
        raise RefreshError(f"Existing cleaned dataset {path} failed integrity checks.")
    return data


def _validate_outputs(cleaned: pd.DataFrame, features: pd.DataFrame, crop: str) -> None:
    if cleaned.empty:
        raise RefreshError(f"Refusing to publish an empty cleaned dataset for {crop}.")
    if cleaned[OUTPUT_COLUMNS].isna().any().any() or cleaned.duplicated(KEY_COLUMNS).any():
        raise RefreshError(f"Cleaned output for {crop} failed required-value or duplicate-key checks.")
    if len(features) != len(cleaned) or features[BASE_COLUMNS].isna().any().any():
        raise RefreshError(f"Feature output for {crop} failed row-count or required-value checks.")
    if features.duplicated(KEY_COLUMNS).any():
        raise RefreshError(f"Feature output for {crop} contains duplicate observation keys.")


def _load_feature_source(processed_dir: Path, crop: str,
                         refreshed: dict[str, tuple[pd.DataFrame, pd.DataFrame]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return matching cleaned/feature sources, using staged refresh data when present."""
    if crop in refreshed:
        return refreshed[crop]
    clean_path = processed_dir / f"mandi_prices_{crop}_cleaned.csv"
    feature_path = processed_dir / "features" / f"mandi_prices_{crop}_features.csv"
    cleaned, features = _load_existing(clean_path), None
    try:
        features = pd.read_csv(feature_path, encoding="utf-8-sig")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise RefreshError(f"Could not read existing feature dataset for {crop}: {exc}") from exc
    missing = (set(BASE_COLUMNS) | set(HISTORICAL_FEATURES)) - set(features.columns)
    if missing:
        raise RefreshError(f"Existing feature dataset for {crop} is missing columns: {sorted(missing)}")
    if features.duplicated(KEY_COLUMNS).any():
        raise RefreshError(f"Existing feature dataset for {crop} contains duplicate observation keys.")
    feature_base = features[BASE_COLUMNS].copy()
    feature_base["Arrival_Date"] = pd.to_datetime(feature_base["Arrival_Date"], errors="coerce")
    clean_base = cleaned[BASE_COLUMNS].copy()
    clean_base["Arrival_Date"] = pd.to_datetime(clean_base["Arrival_Date"], errors="coerce")
    for column in ("Min_Price", "Modal_Price", "Max_Price", "Source_Record_Count"):
        feature_base[column] = pd.to_numeric(feature_base[column], errors="coerce")
        clean_base[column] = pd.to_numeric(clean_base[column], errors="coerce")
    feature_base = feature_base.sort_values(KEY_COLUMNS, kind="stable").reset_index(drop=True)
    clean_base = clean_base.sort_values(KEY_COLUMNS, kind="stable").reset_index(drop=True)
    if not feature_base.equals(clean_base):
        raise RefreshError(f"Existing cleaned and feature datasets are out of sync for {crop}.")
    feature_errors = validate_historical_features(features, features)
    if any(count != 0 for count in feature_errors.values()):
        raise RefreshError(f"Existing historical features failed validation for {crop}: {feature_errors}.")
    return cleaned, features


def _prepare_training_outputs(
    processed_dir: Path,
    refreshed: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
) -> tuple[dict[Path, pd.DataFrame], dict[str, Any]]:
    """Regenerate and validate all six horizon datasets before publication."""
    outputs: dict[Path, pd.DataFrame] = {}
    result: dict[str, Any] = {
        "status": "pending", "csvs_regenerated": 0, "csvs_validated": 0,
        "target_rows_added": 0, "_target_rows_to_add": 0,
        "validation_failures": 0, "failed_crop_horizons": [],
    }
    training_dir = processed_dir / "training"
    try:
        for crop in CROPS:
            _, features = _load_feature_source(processed_dir, crop, refreshed)
            if features.empty:
                raise RefreshError(f"Feature dataset for {crop} has no observations.")
            for horizon in (1, 7):
                label = f"{crop}_{horizon}_day"
                target = target_column_for(horizon)
                key_columns = ["Arrival_Date", "Commodity", "Market", "Variety"]
                generated, _ = build_training_dataset(features, horizon)
                if generated.duplicated(KEY_COLUMNS).any():
                    raise RefreshError("generated observation keys are duplicated")
                if generated[target].isna().any():
                    raise RefreshError("generated target contains missing values")
                target_columns = [column for column in generated if column.startswith("target_price_")]
                if target_columns != [target]:
                    raise RefreshError(f"unexpected target/input columns are present: {target_columns}")
                suspicious_inputs = [
                    column for column in generated.columns if column != target
                    and any(token in column.casefold() for token in (
                        "future", "next_price", "lead_price", "price_after", "target_price_",
                    ))
                ]
                if suspicious_inputs:
                    raise RefreshError(f"future or target-like input columns are present: {suspicious_inputs}")
                mismatches, unverifiable = _audit_target_alignment(
                    generated, target, horizon, features,
                )
                history = validate_historical_features(generated, features)
                split, split_info = assign_chronological_splits(generated, horizon)
                dates = pd.to_datetime(generated["Arrival_Date"], errors="coerce")
                validation_start, test_start = split_info["validation_boundary"], split_info["test_boundary"]
                train_crossings = int((dates.loc[split.eq("train")] + pd.Timedelta(horizon, unit="D") >= validation_start).sum()) if pd.notna(validation_start) else 0
                validation_crossings = int((dates.loc[split.eq("validation")] + pd.Timedelta(horizon, unit="D") >= test_start).sum()) if pd.notna(test_start) else 0
                ordered_parts = all(pd.notna(split_info[name]["start"]) for name in ("train", "validation", "test"))
                chronological = (
                    not ordered_parts or
                    split_info["train"]["end"] < split_info["validation"]["start"]
                    < split_info["test"]["start"]
                )
                if (mismatches or unverifiable or any(value != 0 for value in history.values())
                        or train_crossings or validation_crossings
                        or not split_info["same_date_single_split"] or not chronological):
                    raise RefreshError(
                        f"target/split/feature integrity failed: target mismatches={mismatches}, "
                        f"unverifiable={unverifiable}, historical={history}, "
                        f"horizon crossings={train_crossings}/{validation_crossings}, "
                        f"same-date grouping={split_info['same_date_single_split']}, "
                        f"chronological={chronological}"
                    )
                path = training_dir / f"{label}_training.csv"
                previous_keys: set[tuple[Any, ...]] = set()
                if path.is_file():
                    try:
                        previous = pd.read_csv(path, encoding="utf-8-sig")
                        if set([*KEY_COLUMNS, "Arrival_Date"]).issubset(previous.columns):
                            previous["Arrival_Date"] = pd.to_datetime(previous["Arrival_Date"], errors="coerce").dt.strftime("%Y-%m-%d")
                            previous_keys = set(map(tuple, previous[key_columns].itertuples(index=False, name=None)))
                    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
                        # A corrupt prior file does not affect generated-output validation.
                        previous_keys = set()
                generated_keys = generated[KEY_COLUMNS].copy()
                generated_keys["Arrival_Date"] = pd.to_datetime(generated_keys["Arrival_Date"]).dt.strftime("%Y-%m-%d")
                current_keys = set(map(tuple, generated_keys[key_columns].itertuples(index=False, name=None)))
                result["_target_rows_to_add"] += len(current_keys - previous_keys)
                outputs[path] = generated
                result["csvs_validated"] += 1
    except Exception as exc:
        result["status"] = "failed"
        result["validation_failures"] += 1
        failed = label if "label" in locals() else "unknown"
        result["failed_crop_horizons"].append({"combination": failed, "error": str(exc)})
        result.pop("_target_rows_to_add", None)
        return {}, result
    result["status"] = "success"
    return outputs, result


def _atomic_publish(outputs: dict[Path, pd.DataFrame]) -> list[Path]:
    """Compatibility wrapper for the shared, rollback-capable CSV publisher."""
    try:
        return atomic_publish_dataframes(outputs)
    except ValueError as exc:
        raise RefreshError(str(exc)) from exc


def _append_history(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as history:
        history.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _safe_error_message(error: Exception, api_key: str | None = None) -> str:
    """Redact credentials and API query URLs before persisting/logging errors."""
    message = str(error)
    if api_key:
        message = message.replace(api_key, "[REDACTED]")
    message = re.sub(
        r"(?i)([?&](?:api[-_]?key|access[-_]?token|refresh[-_]?token|token|password|secret)=)[^&\s]+",
        r"\1[REDACTED]", message,
    )
    message = re.sub(
        r"(?i)\b(api[-_]?key|access[-_]?token|refresh[-_]?token|password|secret)(\s*[=:]\s*)[^\s,&;]+",
        r"\1\2[REDACTED]", message,
    )
    message = re.sub(r"(?i)bearer\s+[A-Za-z0-9._~+/-]+=*", "Bearer [REDACTED]", message)
    message = re.sub(
        r"(?<![\w:])/(?:home|tmp|var|mnt|opt|workspace|Users|private)/[^\s,;]+",
        "[PATH]", message,
    )
    return message


def refresh_mandi_data(
    commodities: list[str] | tuple[str, ...] = CROPS,
    days: int = 14,
    dry_run: bool = False,
    *,
    client: DataGovAPIClient | None = None,
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    end_date: date | None = None,
    state: str = DEFAULT_STATE,
    district: str = "Kolkata",
) -> dict[str, Any]:
    """Collect, validate, merge, feature, and safely publish crop datasets."""
    started = datetime.now(timezone.utc)
    normalized = [str(crop).strip().casefold() for crop in commodities]
    if not normalized or any(crop not in CROPS for crop in normalized):
        raise ValueError(f"commodities must be selected from: {', '.join(CROPS)}")
    if len(set(normalized)) != len(normalized):
        raise ValueError("commodities must not contain duplicates")
    _date_window(days, end_date or date.today())
    history_path = processed_dir / "refresh_history.jsonl"
    lock_path = processed_dir / ".refresh.lock"
    report: dict[str, Any] = {
        "started_at": started.isoformat(), "ended_at": None, "status": "failed",
        "commodities": normalized, "days": days, "dry_run": bool(dry_run),
        "records_fetched": 0, "records_accepted": 0, "exact_duplicates_removed": 0,
        "records_rejected": 0, "records_processed": 0,
        "conflicting_observation_groups": 0, "records_added": 0,
        "duration_seconds": None,
        "crops": {}, "files_updated": [], "observations_available_at": None,
        "api_collection_status": "pending",
        "feature_generation": {"status": "pending", "crops_generated": 0, "failed_crops": []},
        "training_dataset_preparation": {
            "status": "pending", "csvs_regenerated": 0, "target_rows_added": 0,
            "validation_failures": 0, "failed_crop_horizons": [],
        },
        "errors": [], "warnings": [],
    }
    api_key: str | None = getattr(getattr(client, "config", None), "api_key", None)
    completed_crop_fetches = 0
    api_fetch_failures = 0
    try:
        with refresh_lock(lock_path):
            active_client = client or DataGovAPIClient(APIConfig.from_env())
            api_key = getattr(getattr(active_client, "config", None), "api_key", api_key)
            outputs: dict[Path, pd.DataFrame] = {}
            refreshed_sources: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
            raw_exports: list[tuple[list[dict[str, Any]], list[dict[str, Any]], str]] = []
            feature_stage_failed = False
            for crop in normalized:
                try:
                    pages, fetched = fetch_window(
                        active_client, crop, days, end_date=end_date, state=state, district=district
                    )
                except Exception as exc:
                    safe_error = _safe_error_message(exc, api_key)
                    api_fetch_failures += 1
                    report["errors"].append(f"{crop}: {safe_error}")
                    report["crops"][crop] = {
                        "records_fetched": 0, "records_accepted": 0, "records_rejected": 0,
                        "records_processed": 0, "exact_duplicates_removed": 0,
                        "conflicting_observation_groups": 0, "records_added": 0,
                        "added_observation_keys": [], "latest_observation_date": None,
                        "files_updated": [], "error": safe_error,
                    }
                    continue
                completed_crop_fetches += 1
                report["records_fetched"] += len(fetched)
                unique = deduplicate_records(fetched)
                report["exact_duplicates_removed"] += len(fetched) - len(unique)
                if fetched:
                    raw_exports.append((pages, unique, crop))
                incoming_frame = pd.DataFrame(unique)
                if incoming_frame.empty:
                    incoming = pd.DataFrame(columns=OUTPUT_COLUMNS)
                else:
                    # Keep only records returned for the requested Kolkata scope.
                    for required, expected in (("State", state), ("District", district)):
                        if required not in incoming_frame.columns:
                            raise RefreshError(f"Fetched {crop} records are missing scope column {required}.")
                        incoming_frame = incoming_frame.loc[
                            incoming_frame[required].astype("string").str.strip().str.casefold()
                            == expected.casefold()
                        ]
                    incoming_frame = incoming_frame.loc[
                        incoming_frame.get("Commodity", pd.Series(index=incoming_frame.index, dtype="string"))
                        .astype("string").str.strip().str.casefold() == crop
                    ]
                    eligible = incoming_frame["Grade"].astype("string").str.strip().str.upper().eq("FAQ")
                    is_onion = incoming_frame["Commodity"].astype("string").str.strip().str.casefold().eq("onion")
                    is_red = incoming_frame["Variety"].astype("string").str.strip().str.casefold().eq("red")
                    has_modelling_candidate = bool((eligible & ~(is_onion & is_red)).any())
                    try:
                        incoming, source_count = preprocess_frame(incoming_frame, f"{crop} API records")
                    except PreprocessingError:
                        report["records_rejected"] += len(unique)
                        raise
                    if source_count and has_modelling_candidate and incoming.empty:
                        report["records_rejected"] += len(unique)
                        raise RefreshError(f"Fetched {crop} records but none passed preprocessing validation.")
                report["records_accepted"] += int(incoming["Source_Record_Count"].sum()) if not incoming.empty else 0
                processed_count = len(incoming)
                accepted_count = int(incoming["Source_Record_Count"].sum()) if not incoming.empty else 0
                rejected_count = max(0, len(fetched) - (len(fetched) - len(unique)) - accepted_count)
                report["records_processed"] += processed_count
                report["records_rejected"] += rejected_count
                if not incoming.empty:
                    # Count duplicate groups with differing price values (same grouping rules as preprocessing).
                    priced = _group_key_frame(incoming_frame)
                    price_cols = ["Min_Price", "Modal_Price", "Max_Price"]
                    for col in price_cols:
                        priced[col] = pd.to_numeric(priced[col], errors="coerce")
                    valid_keys = priced.dropna(subset=[*KEY_COLUMNS, *price_cols])
                    group_size = valid_keys.groupby(KEY_COLUMNS, dropna=False)[price_cols].apply(
                        lambda group: len(group.drop_duplicates())
                    )
                    report["conflicting_observation_groups"] += int((group_size > 1).sum())

                cleaned_path = processed_dir / f"mandi_prices_{crop}_cleaned.csv"
                feature_path = processed_dir / "features" / f"mandi_prices_{crop}_features.csv"
                old = _load_existing(cleaned_path)
                old_key_values = set(map(
                    tuple, _group_key_frame(old)[KEY_COLUMNS].itertuples(index=False, name=None),
                )) if not old.empty else set()
                added_observation_keys = []
                if not incoming.empty:
                    for _, observation in _group_key_frame(incoming)[KEY_COLUMNS].drop_duplicates().iterrows():
                        key_tuple = tuple(observation[column] for column in KEY_COLUMNS)
                        if key_tuple not in old_key_values:
                            added_observation_keys.append({
                                "date": key_tuple[0].strftime("%Y-%m-%d"),
                                "market": str(key_tuple[1]),
                                "commodity": str(key_tuple[2]).casefold(),
                                "variety": str(key_tuple[3]),
                            })
                merged, added = merge_observations(old, incoming)
                latest = pd.to_datetime(merged["Arrival_Date"], errors="coerce").max() if not merged.empty else pd.NaT
                crop_summary = {
                    "records_fetched": len(fetched), "records_accepted": int(incoming["Source_Record_Count"].sum()) if not incoming.empty else 0,
                    "exact_duplicates_removed": len(fetched) - len(unique),
                    "records_rejected": rejected_count,
                    "records_processed": processed_count,
                    "conflicting_observation_groups": int((group_size > 1).sum()) if not incoming.empty else 0,
                    "records_added": added,
                    "added_observation_keys": added_observation_keys,
                    "latest_observation_date": latest.strftime("%Y-%m-%d") if pd.notna(latest) else None,
                    "files_updated": [],
                }
                if incoming.empty:
                    report["warnings"].append(f"{crop}: no valid observations returned; existing history retained.")
                elif not merged.empty:
                    try:
                        feature_data = engineer_features(merged[BASE_COLUMNS])
                        _validate_outputs(merged, feature_data, crop)
                    except Exception as exc:
                        report["feature_generation"]["status"] = "failed"
                        report["feature_generation"]["failed_crops"].append(crop)
                        report["errors"].append(f"feature generation {crop}: {_safe_error_message(exc, api_key)}")
                        crop_summary["feature_generation_status"] = "failed"
                        feature_stage_failed = True
                    else:
                        outputs[cleaned_path] = merged
                        outputs[feature_path] = feature_data
                        refreshed_sources[crop] = (merged, feature_data)
                        report["feature_generation"]["crops_generated"] += 1
                        crop_summary["feature_generation_status"] = "success"
                        crop_summary["files_updated"] = [str(cleaned_path), str(feature_path)]
                report["records_added"] += added
                report["crops"][crop] = crop_summary

            report["api_collection_status"] = (
                "failed" if api_fetch_failures and completed_crop_fetches == 0 else
                "partial_success" if api_fetch_failures else "success"
            )
            if report["feature_generation"]["status"] == "pending":
                report["feature_generation"]["status"] = "success"

            if not dry_run:
                for pages, records, crop in raw_exports:
                    json_path, csv_path = write_exports(pages, records, raw_dir, crop)
                    logger.info("Saved raw response files for %s: %s, %s", crop, json_path.name, csv_path.name)

            if feature_stage_failed:
                report["training_dataset_preparation"]["status"] = "not_run"
                raise RefreshError("Feature generation failed; previous processed datasets were preserved.")

            if dry_run:
                report["training_dataset_preparation"]["status"] = "skipped_dry_run"
                report["feature_generation"]["status"] = "validated_dry_run"
                _, dry_training = _prepare_training_outputs(processed_dir, refreshed_sources)
                report["training_dataset_preparation"] = dry_training
                if dry_training["status"] == "success":
                    dry_training["status"] = "validated_dry_run"
                    dry_training["_target_rows_to_add"] = 0
                else:
                    report["errors"].append("Training dataset validation failed during dry run.")
                    raise RefreshError("Dry-run training dataset validation failed.")
                dry_training.pop("_target_rows_to_add", None)
            else:
                training_outputs, training_status = _prepare_training_outputs(processed_dir, refreshed_sources)
                report["training_dataset_preparation"] = training_status
                if training_status["status"] != "success":
                    details = training_status["failed_crop_horizons"]
                    report["errors"].append(
                        "training dataset preparation/validation failed: "
                        + "; ".join(
                            f"{item['combination']}: {_safe_error_message(Exception(item['error']), api_key)}"
                            for item in details
                        )
                    )
                    raise RefreshError("Training dataset preparation failed; processed outputs were not published.")
                outputs.update(training_outputs)
                try:
                    report["files_updated"] = [str(path) for path in _atomic_publish(outputs)] if outputs else []
                    report["training_dataset_preparation"]["csvs_regenerated"] = len(training_outputs)
                    report["training_dataset_preparation"]["target_rows_added"] = report[
                        "training_dataset_preparation"
                    ].pop("_target_rows_to_add", 0)
                except Exception as exc:
                    report["training_dataset_preparation"]["status"] = "publication_failed"
                    report["training_dataset_preparation"]["csvs_regenerated"] = 0
                    report["training_dataset_preparation"]["target_rows_added"] = 0
                    report["training_dataset_preparation"].pop("_target_rows_to_add", None)
                    report["errors"].append(
                        f"atomic dataset publication failed: {_safe_error_message(exc, api_key)}"
                    )
                    raise RefreshError("Atomic dataset publication failed; previous processed files were restored.") from exc
                if refreshed_sources:
                    report["observations_available_at"] = datetime.now(timezone.utc).isoformat()
            if report["errors"] and completed_crop_fetches == 0:
                report["status"] = "failed"
            elif report["errors"] or report["warnings"]:
                report["status"] = "partial_success"
            else:
                report["status"] = "success"
    except Exception as exc:
        safe_error = _safe_error_message(exc, api_key)
        if not report["errors"] or report["errors"][-1] != safe_error:
            report["errors"].append(safe_error)
        logger.error("Mandi data refresh failed: %s", report["errors"][-1])
    finally:
        if report["api_collection_status"] == "pending":
            report["api_collection_status"] = (
                "failed" if api_fetch_failures and completed_crop_fetches == 0 else
                "partial_success" if api_fetch_failures else "success"
            )
        if report["feature_generation"]["status"] == "pending":
            report["feature_generation"]["status"] = "not_run"
        if report["training_dataset_preparation"]["status"] == "pending":
            report["training_dataset_preparation"]["status"] = "not_run"
        completed = datetime.now(timezone.utc)
        report["ended_at"] = completed.isoformat()
        report["duration_seconds"] = round((completed - started).total_seconds(), 3)
        logger.info("mandi_refresh_summary %s", json.dumps(report, sort_keys=True))
        try:
            _append_history(history_path, report)
        except OSError:
            logger.exception("Could not append mandi refresh history")
            if report["status"] == "success":
                report["warnings"].append("Refresh history could not be written.")
    return report
