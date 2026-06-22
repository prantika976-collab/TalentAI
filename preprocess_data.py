"""
scripts/preprocess_data.py

First-stage preprocessing pipeline for the TalentMatch AI Candidate Ranking
System.

Pipeline:
    Raw Dataset
        ↓
    Candidate Parser
        ↓
    Data Cleaning
        ↓
    Validation
        ↓
    Invalid Record Removal
        ↓
    Cleaned Dataset

Example:
    python preprocess_data.py \
        --input data/raw/candidates.jsonl \
        --output data/processed/cleaned_candidates.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from logger import get_logger
from candidate_parser import CandidateParser
from data_cleaning import DataCleaner
from file_utils import (
    ensure_directory,
    read_jsonl,
    write_json,
    write_parquet,
)

LOGGER = get_logger(__name__)


@dataclass(slots=True)
class ProcessingStats:
    """Pipeline processing statistics."""

    total_records: int = 0
    valid_records: int = 0
    invalid_records: int = 0
    removed_records: int = 0
    processing_time_seconds: float = 0.0


def load_candidates(input_path: str | Path) -> list[dict[str, Any]]:
    """
    Load candidate records from a JSONL dataset.

    Args:
        input_path: Path to raw candidate dataset.

    Returns:
        List of candidate dictionaries.
    """
    LOGGER.info("Loading dataset: %s", input_path)

    try:
        candidates = read_jsonl(input_path)

        if not isinstance(candidates, list):
            raise ValueError("Dataset must contain a list of records.")

        LOGGER.info("Dataset loaded successfully (%d records).", len(candidates))
        return candidates

    except Exception as exc:
        LOGGER.error("Failed to load dataset: %s", exc, exc_info=True)
        raise


def parse_candidates(
    candidates: Iterable[dict[str, Any]],
    parser: CandidateParser,
) -> list[dict[str, Any]]:
    """
    Parse candidate records.

    Args:
        candidates: Raw candidate records.
        parser: Candidate parser instance.

    Returns:
        Parsed candidates.
    """
    parsed_records: list[dict[str, Any]] = []

    for record in candidates:
        try:
            parsed = parser.parse_candidate(record)

            if parsed is None:
                LOGGER.warning("Malformed record skipped.")
                continue

            if hasattr(parsed, "__dict__"):
                parsed_records.append(parsed.__dict__)
            else:
                parsed_records.append(parsed)

        except Exception as exc:
            LOGGER.warning("Failed to parse candidate: %s", exc)

    LOGGER.info("Parsed %d candidate records.", len(parsed_records))
    return parsed_records


def clean_candidates(
    candidates: Iterable[dict[str, Any]],
    cleaner: DataCleaner,
) -> list[dict[str, Any]]:
    """
    Clean candidate records.

    Args:
        candidates: Parsed candidates.
        cleaner: Data cleaning instance.

    Returns:
        Cleaned candidates.
    """
    cleaned_records: list[dict[str, Any]] = []

    for candidate in candidates:
        try:
            result = cleaner.clean_candidate(candidate)

            if hasattr(result, "cleaned_candidate"):
                cleaned_records.append(result.cleaned_candidate)
            else:
                cleaned_records.append(candidate)

        except Exception as exc:
            LOGGER.warning(
                "Cleaning failed for candidate %s: %s",
                candidate.get("candidate_id", "unknown"),
                exc,
            )

    LOGGER.info("Cleaned %d candidate records.", len(cleaned_records))
    return cleaned_records


def validate_candidates(
    candidates: Iterable[dict[str, Any]],
    cleaner: DataCleaner,
) -> tuple[list[dict[str, Any]], int]:
    """
    Validate candidate records.

    Args:
        candidates: Cleaned candidate records.
        cleaner: DataCleaner instance.

    Returns:
        Tuple of (valid_candidates, invalid_count)
    """
    valid_candidates: list[dict[str, Any]] = []
    invalid_count = 0

    for candidate in candidates:
        try:
            validation_result = cleaner.validate_candidate(candidate)

            is_valid = (
                validation_result
                if isinstance(validation_result, bool)
                else len(
                    getattr(validation_result, "validation_errors", [])
                )
                == 0
            )

            if is_valid:
                valid_candidates.append(candidate)
            else:
                invalid_count += 1
                LOGGER.warning(
                    "Invalid candidate removed: %s",
                    candidate.get("candidate_id", "unknown"),
                )

        except Exception as exc:
            invalid_count += 1
            LOGGER.warning(
                "Validation failure for candidate %s: %s",
                candidate.get("candidate_id", "unknown"),
                exc,
            )

    LOGGER.info(
        "Validation complete. Valid=%d Invalid=%d",
        len(valid_candidates),
        invalid_count,
    )

    return valid_candidates, invalid_count


def save_cleaned_dataset(
    candidates: list[dict[str, Any]],
    output_path: str | Path,
) -> None:
    """
    Save cleaned dataset.

    Args:
        candidates: Cleaned candidate records.
        output_path: Output dataset path.
    """
    output_path = Path(output_path)

    ensure_directory(output_path.parent)

    LOGGER.info(
        "Writing cleaned dataset (%d records) -> %s",
        len(candidates),
        output_path,
    )

    write_parquet(candidates,output_path,)

def build_processing_stats(
    total_records: int,
    valid_records: int,
    invalid_records: int,
    elapsed_time: float,
) -> ProcessingStats:
    """
    Build processing statistics.

    Returns:
        ProcessingStats instance.
    """
    return ProcessingStats(
        total_records=total_records,
        valid_records=valid_records,
        invalid_records=invalid_records,
        removed_records=invalid_records,
        processing_time_seconds=round(elapsed_time, 2),
    )


def run_pipeline(
    input_path: str | Path,
    output_path: str | Path,
    report_path: str | Path | None = None,
) -> ProcessingStats:
    """
    Execute preprocessing pipeline.

    Args:
        input_path: Raw dataset path.
        output_path: Cleaned dataset path.
        report_path: Optional report output.

    Returns:
        Processing statistics.
    """
    start_time = time.perf_counter()

    parser = CandidateParser()
    cleaner = DataCleaner()

    raw_candidates = load_candidates(input_path)

    parsed_candidates = parse_candidates(
        raw_candidates,
        parser,
    )

    cleaned_candidates = clean_candidates(
        parsed_candidates,
        cleaner,
    )

    valid_candidates, invalid_count = validate_candidates(
        cleaned_candidates,
        cleaner,
    )

    save_cleaned_dataset(
        valid_candidates,
        output_path,
    )

    elapsed_time = time.perf_counter() - start_time

    stats = build_processing_stats(
        total_records=len(raw_candidates),
        valid_records=len(valid_candidates),
        invalid_records=invalid_count,
        elapsed_time=elapsed_time,
    )

    if report_path:
        ensure_directory(Path(report_path).parent)

        write_json(asdict(stats),report_path,)

        LOGGER.info("Preprocessing report saved: %s", report_path)

    LOGGER.info("Preprocessing completed successfully.")

    return stats


def print_summary(
    stats: ProcessingStats,
    output_path: str | Path,
) -> None:
    """Print final pipeline summary."""
    print()
    print("=====================================")
    print("PREPROCESSING COMPLETE")
    print("=====================================")
    print(f"Total Records:      {stats.total_records}")
    print(f"Valid Records:      {stats.valid_records}")
    print(f"Removed Records:    {stats.removed_records}")
    print(f"Output Path:        {output_path}")
    print(
        f"Processing Time:    "
        f"{stats.processing_time_seconds:.2f} seconds"
    )
    print("=====================================")


def build_arg_parser() -> argparse.ArgumentParser:
    """
    Create CLI argument parser.

    Returns:
        Configured ArgumentParser.
    """
    parser = argparse.ArgumentParser(
        description="TalentMatch AI Candidate Preprocessing Pipeline"
    )

    parser.add_argument(
    "--input",
    default="C:\\Users\\User\\Desktop\\Hackathons 2026\\INDIA RUNS\\candidates.jsonl",
    )

    parser.add_argument(
    "--output",
    default="C:\\Users\\User\\Desktop\\Hackathons 2026\\INDIA RUNS\\cleaned_candidates.parquet",
    )

    parser.add_argument(
    "--report",
    default="C:\\Users\\User\\Desktop\\Hackathons 2026\\INDIA RUNS\\preprocessing_report.json",
    )

    return parser


def main() -> int:
    """CLI entry point."""
    args = build_arg_parser().parse_args()

    try:
        stats = run_pipeline(
            input_path=args.input,
            output_path=args.output,
            report_path=args.report,
        )

        print_summary(
            stats=stats,
            output_path=args.output,
        )

        return 0

    except Exception as exc:
        LOGGER.error(
            "Preprocessing pipeline failed: %s",
            exc,
            exc_info=True,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())