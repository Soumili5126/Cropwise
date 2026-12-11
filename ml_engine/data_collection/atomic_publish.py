"""Atomic publication helpers shared by standalone and refresh pipelines."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

import pandas as pd


OBSERVATION_KEYS = ("Arrival_Date", "Market", "Commodity", "Variety")


def atomic_publish_dataframes(outputs: dict[Path, pd.DataFrame]) -> list[Path]:
    """Stage, validate and replace related CSV outputs with rollback on failure."""
    staged: dict[Path, Path] = {}
    backups: dict[Path, Path] = {}
    published: list[Path] = []
    try:
        for destination, frame in outputs.items():
            destination.parent.mkdir(parents=True, exist_ok=True)
            handle = tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8-sig", newline="", suffix=".tmp",
                prefix=f".{destination.name}.", dir=destination.parent, delete=False,
            )
            temp_path = Path(handle.name)
            handle.close()
            staged[destination] = temp_path
            frame.to_csv(temp_path, index=False, date_format="%Y-%m-%d")
            check = pd.read_csv(temp_path, encoding="utf-8-sig")
            if len(check) != len(frame) or list(check.columns) != list(frame.columns):
                raise ValueError(f"Staged output schema or row count did not validate for {destination.name}.")
            if set(OBSERVATION_KEYS).issubset(check.columns):
                if check[list(OBSERVATION_KEYS)].isna().any().any() or check.duplicated(list(OBSERVATION_KEYS)).any():
                    raise ValueError(f"Staged observation keys did not validate for {destination.name}.")
            weather_keys = ("location_id", "observation_date")
            if set(weather_keys).issubset(check.columns):
                if check[list(weather_keys)].isna().any().any() or check.duplicated(list(weather_keys)).any():
                    raise ValueError(f"Staged weather location/date keys did not validate for {destination.name}.")
            target_columns = [column for column in check.columns if column.startswith("target_price_")]
            if target_columns and (len(target_columns) != 1 or check[target_columns[0]].isna().any()):
                raise ValueError(f"Staged target values did not validate for {destination.name}.")

        for destination in outputs:
            if destination.exists():
                handle = tempfile.NamedTemporaryFile(
                    prefix=f".{destination.name}.backup.", suffix=".tmp",
                    dir=destination.parent, delete=False,
                )
                backup = Path(handle.name)
                handle.close()
                backup.write_bytes(destination.read_bytes())
                backups[destination] = backup

        for destination, temp_path in staged.items():
            os.replace(temp_path, destination)
            published.append(destination)
        return published
    except Exception:
        for destination in reversed(published):
            backup = backups.get(destination)
            if backup and backup.exists():
                os.replace(backup, destination)
            else:
                destination.unlink(missing_ok=True)
        raise
    finally:
        for path in [*staged.values(), *backups.values()]:
            path.unlink(missing_ok=True)
