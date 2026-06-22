"""
scripts/build_features.py

Second-stage offline feature engineering pipeline for the TalentMatch AI
Candidate Ranking System.

Pipeline:
    Cleaned Candidates
            ↓
    Feature Engineering
            ↓
    Feature Validation
            ↓
    Candidate Features Dataset

Example:
    python build_features.py \
        --input data/processed/cleaned_candidates.parquet \
        --output data/processed/candidate_features.parquet \
        --report data/outputs/feature_report.json
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from logger import get_logger
from feature_engineering import FeatureEngineer
from file_utils import (
    ensure_directory,
    read_parquet,
    write_json,
    write_parquet,
)

LOGGER = get_logger(__name__)

DEFAULT_BATCH_SIZE = 1000
PROGRESS_LOG_INTERVAL = 5000


@dataclass(slots=True)
class FeatureBuildStats:
    """
    Statistics generated during feature engineering.
    """

    total_candidates: int = 0
    successful_candidates: int = 0
    failed_candidates: int = 0
    processing_time_seconds: float = 0.0


def load_candidates(input_path: str | Path) -> list[dict[str, Any]]:
    """
    Load cleaned candidate records.

    Args:
        input_path: Path to cleaned candidate dataset.

    Returns:
        List of candidate records.

    Raises:
        RuntimeError: If loading fails.
    """
    try:
        LOGGER.info("Loading cleaned candidate dataset: %s", input_path)

        candidates = read_parquet(input_path)

        if hasattr(candidates, "to_dict"):
            candidates = candidates.to_dict(orient="records")

        if not isinstance(candidates, list):
            raise ValueError(
                "Unable to convert parquet dataset into candidate records."
            )

        LOGGER.info(
            "Loaded %d candidate records from %s",
            len(candidates),
            input_path,
        )

        return candidates

    except Exception as exc:
        LOGGER.error(
            "Failed to load candidate dataset: %s",
            exc,
            exc_info=True,
        )
        raise RuntimeError(
            f"Unable to load candidate dataset: {input_path}"
        ) from exc


def _generate_feature_record(
    candidate: dict[str, Any],
    feature_engineer: FeatureEngineer,
) -> dict[str, Any] | None:
    """
    Generate features for a single candidate.

    Args:
        candidate: Candidate record.
        feature_engineer: Feature engineering instance.

    Returns:
        Feature dictionary or None if generation fails.
    """
    try:
        result = feature_engineer.extract_features(candidate)

        if result is None:
            return None

        if isinstance(result, dict):
            return result

        if hasattr(result, "__dict__"):
            return vars(result)

        return dict(result)

    except Exception as exc:
        LOGGER.warning(
            "Feature generation failed for candidate %s: %s",
            candidate.get("candidate_id", "unknown"),
            exc,
        )
        return None


def generate_features(
    candidates: Iterable[dict[str, Any]],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[list[dict[str, Any]], int]:
    """
    Generate candidate features using batch processing.

    Args:
        candidates: Candidate records.
        batch_size: Processing batch size.

    Returns:
        Tuple of (features, failed_count)
    """
    feature_engineer = FeatureEngineer()

    candidate_list = list(candidates)

    generated_features: list[dict[str, Any]] = []
    failed_count = 0

    total_candidates = len(candidate_list)

    LOGGER.info(
        "Starting feature generation for %d candidates.",
        total_candidates,
    )

    for batch_start in range(0, total_candidates, batch_size):
        batch = candidate_list[
            batch_start : batch_start + batch_size
        ]

        for candidate in batch:
            feature_record = _generate_feature_record(
                candidate,
                feature_engineer,
            )

            if feature_record is None:
                failed_count += 1
                continue

            generated_features.append(feature_record)

        processed = min(
            batch_start + batch_size,
            total_candidates,
        )

        if (
            processed % PROGRESS_LOG_INTERVAL == 0
            or processed == total_candidates
        ):
            LOGGER.info(
                "Feature generation progress: %d/%d candidates",
                processed,
                total_candidates,
            )

    LOGGER.info(
        "Feature generation completed. Success=%d Failed=%d",
        len(generated_features),
        failed_count,
    )

    return generated_features, failed_count


def validate_features(
    features: Iterable[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """
    Validate generated features.

    Validation rules:
        - Feature record must be a dictionary
        - candidate_id must exist
        - Feature record cannot be empty

    Args:
        features: Generated features.

    Returns:
        Tuple of (valid_features, invalid_count)
    """
    valid_features: list[dict[str, Any]] = []
    invalid_count = 0

    for feature in features:
        try:
            if not isinstance(feature, dict):
                invalid_count += 1
                continue

            if not feature:
                invalid_count += 1
                continue

            candidate_id = feature.get("candidate_id")

            if candidate_id in (None, "", "unknown"):
                invalid_count += 1
                continue

            valid_features.append(feature)

        except Exception as exc:
            LOGGER.warning(
                "Feature validation failure: %s",
                exc,
            )
            invalid_count += 1

    LOGGER.info(
        "Validated features. Valid=%d Invalid=%d",
        len(valid_features),
        invalid_count,
    )

    return valid_features, invalid_count


def save_features(
    features: list[dict[str, Any]],
    output_path: str | Path,
) -> None:
    """
    Save generated feature dataset.

    Args:
        features: Feature records.
        output_path: Output parquet path.
    """
    output_path = Path(output_path)

    ensure_directory(output_path.parent)

    LOGGER.info(
        "Saving %d feature records to %s",
        len(features),
        output_path,
    )

    write_parquet(
    features,
    output_path,
    )

    LOGGER.info("Feature dataset saved successfully.")


def run_pipeline(
    input_path: str | Path,
    output_path: str | Path,
    report_path: str | Path | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> FeatureBuildStats:
    """
    Execute complete feature engineering pipeline.

    Args:
        input_path: Cleaned candidate dataset.
        output_path: Output feature dataset.
        report_path: Optional JSON report path.
        batch_size: Batch processing size.

    Returns:
        FeatureBuildStats instance.
    """
    start_time = time.perf_counter()

    candidates = load_candidates(input_path)

    generated_features, generation_failures = generate_features(
        candidates=candidates,
        batch_size=batch_size,
    )

    valid_features, validation_failures = validate_features(
        generated_features,
    )

    save_features(
        valid_features,
        output_path,
    )

    processing_time = (
        time.perf_counter() - start_time
    )

    total_failures = (
        generation_failures
        + validation_failures
    )

    stats = FeatureBuildStats(
        total_candidates=len(candidates),
        successful_candidates=len(valid_features),
        failed_candidates=total_failures,
        processing_time_seconds=round(
            processing_time,
            2,
        ),
    )

    if report_path:
        report_path = Path(report_path)

        ensure_directory(report_path.parent)

        write_json(
            asdict(stats),
            report_path,
        )

        LOGGER.info(
            "Feature engineering report saved to %s",
            report_path,
        )

    return stats


def print_summary(
    stats: FeatureBuildStats,
    output_path: str | Path,
) -> None:
    """
    Print pipeline summary.
    """
    print()
    print("=====================================")
    print("FEATURE ENGINEERING COMPLETE")
    print("=====================================")
    print(f"Total Candidates:      {stats.total_candidates}")
    print(
        f"Successful Candidates: {stats.successful_candidates}"
    )
    print(
        f"Failed Candidates:     {stats.failed_candidates}"
    )
    print(f"Output Path:           {output_path}")
    print(
        f"Processing Time:       "
        f"{stats.processing_time_seconds:.2f} seconds"
    )
    print("=====================================")


def build_arg_parser() -> argparse.ArgumentParser:
    """
    Build CLI parser.

    Returns:
        Configured ArgumentParser.
    """
    parser = argparse.ArgumentParser(
        description=(
            "TalentMatch AI Feature Engineering Pipeline"
        )
    )

    parser.add_argument(
    "--input",
    default=r"C:\Users\User\Desktop\Hackathons 2026\INDIA RUNS\cleaned_candidates.parquet",
    help="Input cleaned candidate parquet dataset.",
    )

    parser.add_argument(
    "--output",
    default=r"C:\Users\User\Desktop\Hackathons 2026\INDIA RUNS\candidate_features.parquet",
    help="Output candidate features parquet dataset.",
    )

    parser.add_argument(
    "--report",
    default=r"C:\Users\User\Desktop\Hackathons 2026\INDIA RUNS\feature_report.json",
    help="Optional JSON report output path.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Batch size used during feature generation.",
    )

    return parser


def main() -> int:
    """
    CLI entry point.

    Returns:
        Exit status code.
    """
    if len(sys.argv) == 1:
        args = build_arg_parser().parse_args([])
    else:
        args = build_arg_parser().parse_args()

    try:
        stats = run_pipeline(
            input_path=args.input,
            output_path=args.output,
            report_path=args.report,
            batch_size=args.batch_size,
        )

        print_summary(
            stats=stats,
            output_path=args.output,
        )

        return 0

    except Exception as exc:
        LOGGER.error(
            "Feature engineering pipeline failed: %s",
            exc,
            exc_info=True,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())