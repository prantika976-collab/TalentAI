"""
app/utils/file_utils.py

Centralized file handling utilities for the TalentMatch AI Candidate Ranking
System.

This module provides production-grade file management capabilities including:

- File reading and writing
- Path utilities
- Metadata extraction
- Export helpers
- Validation utilities
- Statistics helpers
- Safe file deletion
- Multi-format support

Supported formats:
- JSON
- JSONL
- CSV
- Parquet
- NumPy NPY
- Pickle
- YAML
- Plain text

Example:
    from app.utils.file_utils import write_json, read_json

    write_json({"name": "TalentMatch"}, "config.json")
    data = read_json("config.json")
"""

from __future__ import annotations

import csv
import json
import os
import pickle
import shutil
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

try:
    import yaml
except ImportError:
    yaml = None

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    from logger import get_logger
except Exception:
    import logging

    def get_logger(name: str) -> logging.Logger:
        return logging.getLogger(name)


LOGGER = get_logger(__name__)


# =============================================================================
# Exceptions
# =============================================================================


class FileUtilsError(Exception):
    """Base exception for file utility operations."""


class FileReadError(FileUtilsError):
    """Raised when file reading fails."""


class FileWriteError(FileUtilsError):
    """Raised when file writing fails."""


class UnsupportedFileTypeError(FileUtilsError):
    """Raised when file type is unsupported."""


# =============================================================================
# Constants
# =============================================================================


SUPPORTED_EXTENSIONS = {
    ".json",
    ".jsonl",
    ".csv",
    ".parquet",
    ".npy",
    ".pkl",
    ".pickle",
    ".yaml",
    ".yml",
    ".txt",
}


# =============================================================================
# Data Models
# =============================================================================


@dataclass(slots=True)
class FileMetadata:
    """
    Metadata representation for a file.

    Attributes:
        file_path:
            Absolute file path.
        file_size_bytes:
            File size in bytes.
        created_time:
            File creation timestamp.
        modified_time:
            Last modification timestamp.
        extension:
            File extension.
    """

    file_path: str
    file_size_bytes: int
    created_time: str
    modified_time: str
    extension: str


# =============================================================================
# Path Utilities
# =============================================================================


def ensure_directory(directory: str | Path) -> Path:
    """
    Ensure a directory exists.

    Args:
        directory:
            Directory path.

    Returns:
        Path object.
    """
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    return path


def create_directory(directory: str | Path) -> Path:
    """
    Create directory if missing.

    Args:
        directory:
            Directory path.

    Returns:
        Created path.
    """
    return ensure_directory(directory)


def path_exists(path: str | Path) -> bool:
    """Check if path exists."""
    return Path(path).exists()


def is_file(path: str | Path) -> bool:
    """Check if path is a file."""
    return Path(path).is_file()


def is_directory(path: str | Path) -> bool:
    """Check if path is a directory."""
    return Path(path).is_dir()


def resolve_path(path: str | Path) -> Path:
    """
    Resolve path safely.

    Args:
        path:
            Input path.

    Returns:
        Absolute resolved path.
    """
    return Path(path).expanduser().resolve()


# =============================================================================
# Validation Helpers
# =============================================================================


def validate_file_exists(filepath: str | Path) -> None:
    """
    Validate file existence.

    Args:
        filepath:
            File path.

    Raises:
        FileNotFoundError:
            If file does not exist.
    """
    if not Path(filepath).exists():
        raise FileNotFoundError(f"File not found: {filepath}")


def validate_supported_extension(filepath: str | Path) -> None:
    """
    Validate supported file extension.

    Args:
        filepath:
            File path.

    Raises:
        UnsupportedFileTypeError:
            If extension unsupported.
    """
    extension = Path(filepath).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported extension: {extension}"
        )


# =============================================================================
# Readers
# =============================================================================


def read_json(filepath: str | Path) -> Dict[str, Any]:
    """Read JSON file."""
    try:
        validate_file_exists(filepath)

        with open(filepath, "r", encoding="utf-8") as file:
            return json.load(file)

    except Exception as exc:
        raise FileReadError(str(exc)) from exc


def read_jsonl(filepath: str | Path) -> List[Dict[str, Any]]:
    """Read JSONL file."""
    try:
        validate_file_exists(filepath)

        records: List[Dict[str, Any]] = []

        with open(filepath, "r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()

                if line:
                    records.append(json.loads(line))

        return records

    except Exception as exc:
        raise FileReadError(str(exc)) from exc


def read_csv(filepath: str | Path) -> List[Dict[str, Any]]:
    """Read CSV file."""
    try:
        validate_file_exists(filepath)

        with open(filepath, "r", encoding="utf-8") as file:
            return list(csv.DictReader(file))

    except Exception as exc:
        raise FileReadError(str(exc)) from exc


def read_parquet(filepath: str | Path) -> Any:
    """Read parquet file."""
    if pd is None:
        raise FileReadError(
            "Pandas required for parquet operations."
        )

    try:
        validate_file_exists(filepath)
        return pd.read_parquet(filepath)

    except Exception as exc:
        raise FileReadError(str(exc)) from exc


def read_npy(filepath: str | Path) -> np.ndarray:
    """Read NumPy array."""
    try:
        validate_file_exists(filepath)
        return np.load(filepath, allow_pickle=True)

    except Exception as exc:
        raise FileReadError(str(exc)) from exc


def read_pickle(filepath: str | Path) -> Any:
    """Read pickle file."""
    try:
        validate_file_exists(filepath)

        with open(filepath, "rb") as file:
            return pickle.load(file)

    except Exception as exc:
        raise FileReadError(str(exc)) from exc


def read_yaml(filepath: str | Path) -> Dict[str, Any]:
    """Read YAML file."""
    if yaml is None:
        raise FileReadError("PyYAML is required.")

    try:
        validate_file_exists(filepath)

        with open(filepath, "r", encoding="utf-8") as file:
            return yaml.safe_load(file)

    except Exception as exc:
        raise FileReadError(str(exc)) from exc


def read_text(filepath: str | Path) -> str:
    """Read text file."""
    try:
        validate_file_exists(filepath)

        with open(filepath, "r", encoding="utf-8") as file:
            return file.read()

    except Exception as exc:
        raise FileReadError(str(exc)) from exc


# =============================================================================
# Writers
# =============================================================================


def _prepare_for_serialization(data: Any) -> Any:
    """Prepare objects for serialization."""
    if is_dataclass(data):
        return asdict(data)

    if isinstance(data, list):
        return [
            asdict(item) if is_dataclass(item) else item
            for item in data
        ]

    return data


def write_json(data: Any, filepath: str | Path) -> None:
    """Write JSON file."""
    try:
        ensure_directory(Path(filepath).parent)

        with open(filepath, "w", encoding="utf-8") as file:
            json.dump(
                _prepare_for_serialization(data),
                file,
                indent=4,
                ensure_ascii=False,
            )

    except Exception as exc:
        raise FileWriteError(str(exc)) from exc


def write_jsonl(
    records: Iterable[Dict[str, Any]],
    filepath: str | Path,
) -> None:
    """Write JSONL file."""
    try:
        ensure_directory(Path(filepath).parent)

        with open(filepath, "w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record))
                file.write("\n")

    except Exception as exc:
        raise FileWriteError(str(exc)) from exc


def write_csv(
    rows: List[Dict[str, Any]],
    filepath: str | Path,
) -> None:
    """Write CSV file."""
    try:
        if not rows:
            return

        ensure_directory(Path(filepath).parent)

        with open(
            filepath,
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(rows[0].keys()),
            )
            writer.writeheader()
            writer.writerows(rows)

    except Exception as exc:
        raise FileWriteError(str(exc)) from exc


def write_parquet(data: Any, filepath: str | Path) -> None:
    """Write parquet file."""
    if pd is None:
        raise FileWriteError(
            "Pandas required for parquet operations."
        )

    try:
        ensure_directory(Path(filepath).parent)

        if isinstance(data, pd.DataFrame):
            data.to_parquet(filepath, index=False)
        else:
            pd.DataFrame(data).to_parquet(
                filepath,
                index=False,
            )

    except Exception as exc:
        raise FileWriteError(str(exc)) from exc


def write_npy(
    array: np.ndarray,
    filepath: str | Path,
) -> None:
    """Write NumPy array."""
    try:
        ensure_directory(Path(filepath).parent)
        np.save(filepath, array)

    except Exception as exc:
        raise FileWriteError(str(exc)) from exc


def write_pickle(
    obj: Any,
    filepath: str | Path,
) -> None:
    """Write pickle file."""
    try:
        ensure_directory(Path(filepath).parent)

        with open(filepath, "wb") as file:
            pickle.dump(obj, file)

    except Exception as exc:
        raise FileWriteError(str(exc)) from exc


def write_yaml(
    data: Any,
    filepath: str | Path,
) -> None:
    """Write YAML file."""
    if yaml is None:
        raise FileWriteError("PyYAML required.")

    try:
        ensure_directory(Path(filepath).parent)

        with open(filepath, "w", encoding="utf-8") as file:
            yaml.safe_dump(
                _prepare_for_serialization(data),
                file,
                sort_keys=False,
            )

    except Exception as exc:
        raise FileWriteError(str(exc)) from exc


def write_text(
    text: str,
    filepath: str | Path,
) -> None:
    """Write text file."""
    try:
        ensure_directory(Path(filepath).parent)

        with open(filepath, "w", encoding="utf-8") as file:
            file.write(text)

    except Exception as exc:
        raise FileWriteError(str(exc)) from exc


# =============================================================================
# Metadata Utilities
# =============================================================================


def get_file_metadata(filepath: str | Path) -> FileMetadata:
    """
    Extract file metadata.

    Args:
        filepath:
            File path.

    Returns:
        FileMetadata object.
    """
    validate_file_exists(filepath)

    path = resolve_path(filepath)
    stat = path.stat()

    return FileMetadata(
        file_path=str(path),
        file_size_bytes=stat.st_size,
        created_time=datetime.fromtimestamp(
            stat.st_ctime
        ).isoformat(),
        modified_time=datetime.fromtimestamp(
            stat.st_mtime
        ).isoformat(),
        extension=path.suffix.lower(),
    )


def list_files(directory: str | Path) -> List[Path]:
    """
    List files recursively.

    Args:
        directory:
            Root directory.

    Returns:
        List of files.
    """
    path = Path(directory)

    if not path.exists():
        return []

    return [p for p in path.rglob("*") if p.is_file()]


def find_files_by_extension(
    directory: str | Path,
    extension: str,
) -> List[Path]:
    """
    Find files by extension.

    Args:
        directory:
            Root directory.
        extension:
            Extension filter.

    Returns:
        Matching files.
    """
    extension = extension.lower()

    return [
        file
        for file in list_files(directory)
        if file.suffix.lower() == extension
    ]


def get_directory_size(directory: str | Path) -> int:
    """
    Get directory size in bytes.

    Args:
        directory:
            Directory path.

    Returns:
        Total size in bytes.
    """
    total = 0

    for file in list_files(directory):
        try:
            total += file.stat().st_size
        except OSError:
            continue

    return total


# =============================================================================
# Export Helpers
# =============================================================================


def export_rankings_csv(
    rankings: List[Any],
    filepath: str | Path,
) -> None:
    """
    Export ranking results to CSV.

    Compatible with ranking_agent outputs.

    Args:
        rankings:
            Ranked candidates.
        filepath:
            Output file.
    """
    rows: List[Dict[str, Any]] = []

    for item in rankings:
        if is_dataclass(item):
            rows.append(asdict(item))
        elif isinstance(item, dict):
            rows.append(item)

    write_csv(rows, filepath)


def export_explanations_json(
    explanations: List[Any],
    filepath: str | Path,
) -> None:
    """
    Export explanations to JSON.

    Compatible with explanation_agent outputs.

    Args:
        explanations:
            Explanation objects.
        filepath:
            Output path.
    """
    write_json(explanations, filepath)


# =============================================================================
# Statistics Helpers
# =============================================================================


def count_jsonl_records(filepath: str | Path) -> int:
    """
    Count JSONL records.

    Args:
        filepath:
            JSONL path.

    Returns:
        Record count.
    """
    validate_file_exists(filepath)

    count = 0

    with open(filepath, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                count += 1

    return count


def count_csv_rows(filepath: str | Path) -> int:
    """
    Count CSV rows excluding header.

    Args:
        filepath:
            CSV path.

    Returns:
        Row count.
    """
    validate_file_exists(filepath)

    with open(filepath, "r", encoding="utf-8") as file:
        return max(sum(1 for _ in file) - 1, 0)


# =============================================================================
# Safe Delete
# =============================================================================


def safe_delete(path: str | Path) -> bool:
    """
    Safely delete file or directory.

    Args:
        path:
            Target path.

    Returns:
        True if deleted.
    """
    target = Path(path)

    try:
        if not target.exists():
            return False

        if target.is_file():
            target.unlink()
        else:
            shutil.rmtree(target)

        return True

    except Exception:
        LOGGER.exception(
            "Failed to delete path: %s",
            target,
        )
        return False


# =============================================================================
# Demonstration
# =============================================================================


if __name__ == "__main__":
    demo_dir = Path("demo_output")

    print("\n=== DIRECTORY CREATION ===")
    create_directory(demo_dir)

    sample_data = {
        "candidate_id": "C001",
        "name": "Alice",
        "score": 95.4,
    }

    json_file = demo_dir / "sample.json"
    csv_file = demo_dir / "sample.csv"
    txt_file = demo_dir / "sample.txt"

    print("\n=== FILE WRITING ===")
    write_json(sample_data, json_file)
    write_csv([sample_data], csv_file)
    write_text("TalentMatch Demo", txt_file)

    print("\n=== FILE READING ===")
    print(read_json(json_file))
    print(read_csv(csv_file))
    print(read_text(txt_file))

    print("\n=== METADATA ===")
    metadata = get_file_metadata(json_file)
    print(metadata)

    print("\n=== FILE LISTING ===")
    for file in list_files(demo_dir):
        print(file)

    print("\n=== EXPORT HELPERS ===")

    rankings = [
        {
            "candidate_id": "C001",
            "rank": 1,
            "score": 95,
        }
    ]

    export_rankings_csv(
        rankings,
        demo_dir / "rankings.csv",
    )

    export_explanations_json(
        [{"candidate_id": "C001"}],
        demo_dir / "explanations.json",
    )

    print("\n=== DIRECTORY SIZE ===")
    print(
        f"{get_directory_size(demo_dir)} bytes"
    )

    print("\n=== JSONL STATS ===")

    jsonl_file = demo_dir / "sample.jsonl"

    write_jsonl(
        [
            {"id": 1},
            {"id": 2},
            {"id": 3},
        ],
        jsonl_file,
    )

    print(
        f"JSONL records: "
        f"{count_jsonl_records(jsonl_file)}"
    )

    print("\n=== COMPLETE ===")