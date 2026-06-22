"""
scripts/generate_embeddings.py

Third-stage offline embedding generation pipeline for the TalentMatch AI
Candidate Ranking System.

Pipeline:
    Candidate Features Dataset
            ↓
    Embedding Generator
            ↓
    Embedding Validation
            ↓
    candidate_embeddings.npy
            ↓
    embedding_metadata.json

Example:
    python generate_embeddings.py \
        --input data/processed/candidate_features.parquet \
        --output data/processed/candidate_embeddings.npy \
        --metadata data/processed/embedding_metadata.json
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from logger import get_logger
from embedding_generator import EmbeddingGenerator
from file_utils import (
    ensure_directory,
    read_parquet,
    write_json,
    write_npy,
)

LOGGER = get_logger(__name__)

DEFAULT_BATCH_SIZE = 512
PROGRESS_LOG_INTERVAL = 5000


@dataclass(slots=True)
class EmbeddingGenerationStats:
    """
    Statistics collected during embedding generation.
    """

    total_candidates: int
    successful_candidates: int
    failed_candidates: int
    embedding_dimension: int
    generation_time_seconds: float


def load_feature_dataset(
    input_path: str | Path,
) -> list[dict[str, Any]]:
    """
    Load candidate feature dataset.

    Args:
        input_path: Feature dataset path.

    Returns:
        List of feature records.

    Raises:
        RuntimeError: If loading fails.
    """
    try:
        LOGGER.info(
            "Loading feature dataset from %s",
            input_path,
        )

        records = read_parquet(input_path)

        if hasattr(records, "to_dict"):
            records = records.to_dict(orient="records")

        if not isinstance(records, list):
            raise ValueError(
                "Unable to convert feature dataset into records."
            )

        LOGGER.info(
            "Loaded %d candidate feature records.",
            len(records),
        )

        return records

    except Exception as exc:
        LOGGER.error(
            "Failed to load feature dataset: %s",
            exc,
            exc_info=True,
        )
        raise RuntimeError(
            f"Unable to load feature dataset: {input_path}"
        ) from exc


def _candidate_to_text(
    candidate: dict[str, Any],
) -> str:
    """
    Convert feature record into text representation.

    Args:
        candidate: Candidate feature record.

    Returns:
        Text used for embedding generation.
    """
    values: list[str] = []

    for value in candidate.values():
        if value is None:
            continue

        if isinstance(value, (list, tuple, set)):
            values.extend(str(item) for item in value)

        elif isinstance(value, dict):
            values.extend(
                f"{key}:{val}"
                for key, val in value.items()
            )

        else:
            values.append(str(value))

    return " ".join(values).strip()


def generate_embeddings(
    feature_records: list[dict[str, Any]],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[np.ndarray, list[str], int]:
    """
    Generate embeddings for all candidates.

    Args:
        feature_records: Candidate feature dataset.
        batch_size: Processing batch size.

    Returns:
        Tuple:
            embeddings
            candidate_ids
            failed_count
    """
    generator = EmbeddingGenerator()

    all_embeddings: list[np.ndarray] = []
    candidate_ids: list[str] = []
    failed_count = 0

    total_records = len(feature_records)

    LOGGER.info(
        "Starting embedding generation for %d candidates.",
        total_records,
    )
    
    batch_timer = time.perf_counter()

    for batch_start in range(
        0,
        total_records,
        batch_size,
    ):
        batch = feature_records[
            batch_start : batch_start + batch_size
        ]

        batch_texts = []
        batch_ids = []

        for candidate in batch:

            try:

                candidate_id = str(
                candidate.get(
                "candidate_id",
                f"candidate_{len(candidate_ids)}",
                )
          )

                text = _candidate_to_text(candidate)

                if not text:
                    raise ValueError(
                    "Empty candidate feature text."
                    )

                batch_texts.append(text)
                batch_ids.append(candidate_id)

            except Exception as exc:

                failed_count += 1

                LOGGER.warning(
                "Candidate skipped: %s",
                exc,
                )
        
        if batch_texts:

            batch_embeddings = (
            generator.generate_text_embeddings(
            batch_texts,
            batch_size=batch_size,
            )
            )

            all_embeddings.append(
            batch_embeddings.astype(
            np.float32
            )
            )

            candidate_ids.extend(
            batch_ids
            )

        processed = min(
            batch_start + batch_size,
            total_records,
        )

        if (
        processed % PROGRESS_LOG_INTERVAL == 0
        or processed == total_records
        ):
            elapsed = (
                time.perf_counter()
                - batch_timer
            )

            LOGGER.info(
                "Embedding progress: %d/%d "
                "(%.2f sec)",
                processed,
                total_records,
                elapsed,
            )

    if not all_embeddings:
        raise RuntimeError(
            "No embeddings generated."
        )

    embeddings = np.concatenate(all_embeddings,axis=0,)

    LOGGER.info(
    "Generated %d candidate embeddings.",
    embeddings.shape[0],
    )

    return (
        embeddings,
        candidate_ids,
        failed_count,
    )


def validate_embeddings(
    embeddings: np.ndarray,
) -> None:
    """
    Validate generated embeddings.

    Validation:
        - Non-empty
        - Correct dimensionality
        - Finite values
        - No zero-length vectors

    Args:
        embeddings: Generated embeddings.

    Raises:
        ValueError: Validation failure.
    """
    LOGGER.info(
        "Validating generated embeddings."
    )

    if embeddings.size == 0:
        raise ValueError(
            "Embedding matrix is empty."
        )

    if embeddings.ndim != 2:
        raise ValueError(
            "Embedding matrix must be 2-dimensional."
        )

    if embeddings.shape[1] <= 0:
        raise ValueError(
            "Invalid embedding dimension."
        )

    if not np.isfinite(
        embeddings
    ).all():
        raise ValueError(
            "Embeddings contain non-finite values."
        )

    norms = np.linalg.norm(
        embeddings,
        axis=1,
    )

    if np.any(norms == 0):
        raise ValueError(
            "Zero-length embedding vectors detected."
        )

    LOGGER.info(
        "Embedding validation successful."
    )


def save_embeddings(
    embeddings: np.ndarray,
    candidate_ids: list[str],
    output_path: str | Path,
) -> None:
    """
    Save embeddings to NPY file.

    Args:
        embeddings: Embedding matrix.
        candidate_ids: List of candidate IDs.
        output_path: Output path.
    """
    mapping_path = (
    Path(output_path)
    .with_name(
        "candidate_mapping.json"
    )
    )

    ensure_directory(
    mapping_path.parent
)

    write_json(
    {
        "candidate_ids": candidate_ids
    },
    mapping_path,
)

    LOGGER.info(
    "Candidate mapping saved to %s",
    mapping_path,
)
    output_path = Path(output_path)

    ensure_directory(
        output_path.parent
    )

    write_npy(
    embeddings,
    output_path,
)
    
    LOGGER.info(
        "Embeddings saved to %s",
        output_path,
    )


def save_metadata(
    metadata: dict[str, Any],
    metadata_path: str | Path,
) -> None:
    """
    Save embedding metadata.

    Args:
        metadata: Metadata dictionary.
        metadata_path: Metadata file path.
    """
    metadata_path = Path(
        metadata_path
    )

    ensure_directory(
        metadata_path.parent
    )

    write_json(
    metadata,
    metadata_path,
)

    LOGGER.info(
        "Embedding metadata saved to %s",
        metadata_path,
    )


def run_pipeline(
    input_path: str | Path,
    output_path: str | Path,
    metadata_path: str | Path,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> EmbeddingGenerationStats:
    """
    Execute embedding generation pipeline.

    Args:
        input_path: Candidate features dataset.
        output_path: Embedding output path.
        metadata_path: Metadata output path.
        batch_size: Batch size.

    Returns:
        EmbeddingGenerationStats.
    """
    start_time = time.perf_counter()

    feature_records = load_feature_dataset(
        input_path,
    )

    (
        embeddings,
        candidate_ids,
        failed_count,
    ) = generate_embeddings(
        feature_records,
        batch_size=batch_size,
    )

    validate_embeddings(
        embeddings,
    )

    save_embeddings(
    embeddings,
    candidate_ids,
    output_path,
    )

    elapsed_time = (
        time.perf_counter()
        - start_time
    )

    model_name = EmbeddingGenerator.DEFAULT_MODEL

    metadata = {
        "total_candidates": len(
            candidate_ids
        ),
        "embedding_dimension": int(
            embeddings.shape[1]
        ),
        "model_name": model_name,
        "generation_time_seconds": round(
            elapsed_time,
            2,
        ),
        "generation_timestamp": (
            datetime.now(
                UTC
            ).isoformat()
        ),
        "successful_candidates": len(candidate_ids),
    }

    save_metadata(
        metadata,
        metadata_path,
    )

    return EmbeddingGenerationStats(
        total_candidates=len(
            feature_records
        ),
        successful_candidates=len(
            candidate_ids
        ),
        failed_candidates=failed_count,
        embedding_dimension=int(
            embeddings.shape[1]
        ),
        generation_time_seconds=round(
            elapsed_time,
            2,
        ),
    )


def print_summary(
    stats: EmbeddingGenerationStats,
    output_path: str | Path,
    metadata_path: str | Path,
) -> None:
    """
    Print pipeline summary.

    Args:
        stats: Pipeline statistics.
        output_path: Embedding output path.
        metadata_path: Metadata output path.
    """
    print()
    print(
        "====================================="
    )
    print(
        "EMBEDDING GENERATION COMPLETE"
    )
    print(
        "====================================="
    )
    print(
        f"Total Candidates:      "
        f"{stats.total_candidates}"
    )
    print(
        f"Successful Candidates: "
        f"{stats.successful_candidates}"
    )
    print(
        f"Failed Candidates:     "
        f"{stats.failed_candidates}"
    )
    print(
        f"Embedding Dimension:   "
        f"{stats.embedding_dimension}"
    )
    print(
        f"Embeddings Output:     "
        f"{output_path}"
    )
    print(
        f"Metadata Output:       "
        f"{metadata_path}"
    )
    print(
        f"Processing Time:       "
        f"{stats.generation_time_seconds:.2f} "
        f"seconds"
    )
    print(
        "====================================="
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """
    Build CLI parser.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description=(
            "TalentMatch AI Embedding "
            "Generation Pipeline"
        )
    )

    parser.add_argument(
    "--input",
    default=r"C:\Users\User\Desktop\Hackathons 2026\INDIA RUNS\candidate_features.parquet",
    help="Candidate features parquet file.",
)

    parser.add_argument(
    "--output",
    default=r"C:\Users\User\Desktop\Hackathons 2026\INDIA RUNS\candidate_embeddings.npy",
    help="Embeddings NPY output file.",
    )

    parser.add_argument(
    "--metadata",
    default=r"C:\Users\User\Desktop\Hackathons 2026\INDIA RUNS\embedding_metadata.json",
    help="Metadata JSON output file.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Batch processing size.",
    )

    return parser


def main() -> int:
    """
    CLI entry point.

    Returns:
        Process exit code.
    """
    if len(sys.argv) == 1:
        args = build_arg_parser().parse_args([])
    else:
        args = build_arg_parser().parse_args()

    try:
        stats = run_pipeline(
            input_path=args.input,
            output_path=args.output,
            metadata_path=args.metadata,
            batch_size=args.batch_size,
        )

        print_summary(
            stats=stats,
            output_path=args.output,
            metadata_path=args.metadata,
        )

        return 0

    except Exception as exc:
        LOGGER.error(
            "Embedding pipeline failed: %s",
            exc,
            exc_info=True,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
    