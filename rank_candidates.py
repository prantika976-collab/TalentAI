"""
scripts/rank_candidates.py

Fourth-stage offline candidate ranking pipeline for the
TalentMatch AI Candidate Ranking System.

Pipeline
--------
job_description.txt
        ↓
JD Agent
        ↓
JD Embedding
        ↓
Semantic Search
        ↓
Candidate Retrieval
        ↓
Scoring Engine
        ↓
Ranking Agent
        ↓
rankings.csv

Example
-------
python rank_candidates.py \
    --features data/processed/candidate_features.parquet \
    --embeddings data/processed/candidate_embeddings.npy \
    --mapping data/processed/candidate_mapping.json \
    --job-description job_description.txt \
    --output data/outputs/rankings.csv \
    --report data/outputs/ranking_report.json
"""

from __future__ import annotations

import argparse
import json
import time
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, UTC
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from logger import get_logger
from embedding_generator import EmbeddingGenerator
from semantic_search import SemanticSearch
from behavior_score import BehaviorScorer
from experience_score import ExperienceScorer
from final_ranker import FinalRanker
from integrity_score import IntegrityScorer
from semantic_score import SemanticScorer
from skill_score import SkillScorer
from file_utils import (
    read_json,
    read_npy,
    read_parquet,
    read_text,
    write_csv,
    write_json,
)

logger = get_logger(__name__)


# ---------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------


@dataclass(slots=True)
class RankedCandidate:
    """Recruiter-facing ranked candidate."""

    candidate_id: str
    rank: int
    final_score: float
    semantic_score: float
    skill_score: float
    experience_score: float
    behavior_score: float
    integrity_score: float


@dataclass(slots=True)
class RankingStats:
    """Pipeline execution statistics."""

    total_candidates: int
    retrieved_candidates: int
    ranked_candidates: int
    processing_time_seconds: float


# ---------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------


def load_candidate_features(path: str) -> List[Dict[str, Any]]:
    """Load candidate feature dataset."""
    logger.info("Loading candidate features: %s", path)

    data = read_parquet(path)

    if hasattr(data, "to_dict"):
        return data.to_dict(orient="records")

    return list(data)


def load_embeddings(path: str) -> np.ndarray:
    """Load candidate embeddings."""
    logger.info("Loading embeddings: %s", path)
    return np.asarray(read_npy(path), dtype=np.float32)


def load_candidate_mapping(path: str) -> Dict[str, Any]:
    """Load candidate mapping metadata."""
    logger.info("Loading candidate mapping: %s", path)
    return read_json(path)


def load_job_description(path: str) -> str:
    """Load raw job description."""
    logger.info("Loading job description: %s", path)

    text = read_text(path)

    if not text.strip():
        raise ValueError("Job description is empty.")

    return text


# ---------------------------------------------------------------------
# Embedding & Retrieval
# ---------------------------------------------------------------------


def generate_jd_embedding(
    job_description: str,
    embedding_generator: EmbeddingGenerator,
) -> np.ndarray:
    """Generate job description embedding."""
    logger.info("Generating job embedding.")
    return np.asarray(
        embedding_generator.generate_job_embedding(job_description),
        dtype=np.float32,
    )


def retrieve_candidates(
    candidate_ids: Sequence[str],
    candidate_embeddings: np.ndarray,
    job_embedding: np.ndarray,
    top_k: int = 500,
) -> List[Any]:
    """Perform semantic retrieval."""
    logger.info("Running semantic retrieval.")

    search_engine = SemanticSearch(
        candidate_ids=list(candidate_ids),
        candidate_embeddings=candidate_embeddings,
    )

    return search_engine.search(
        job_embedding=job_embedding,
        top_k=top_k,
    )


# ---------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------


def score_candidates(
    candidates: List[Dict[str, Any]],
    job_description: str,
) -> List[RankedCandidate]:
    """
    Score candidates using all TalentMatch scoring modules.
    """

    logger.info("Scoring %s candidates.", len(candidates))

    semantic_scorer = SemanticScorer()
    skill_scorer = SkillScorer()
    experience_scorer = ExperienceScorer()
    behavior_scorer = BehaviorScorer()
    integrity_scorer = IntegrityScorer()

    final_ranker = FinalRanker(
        semantic_scorer=semantic_scorer,
        skill_scorer=skill_scorer,
        experience_scorer=experience_scorer,
        behavior_scorer=behavior_scorer,
        integrity_scorer=integrity_scorer,
    )

    ranking_results = final_ranker.rank_candidates(
        candidates=candidates,
        job_description=job_description,
    )

    ranked: List[RankedCandidate] = []

    for result in ranking_results:
        ranked.append(
            RankedCandidate(
                candidate_id=result.candidate_id,
                rank=result.rank,
                final_score=round(float(result.final_score), 4),
                semantic_score=round(float(result.semantic_score), 4),
                skill_score=round(float(result.skill_score), 4),
                experience_score=round(float(result.experience_score), 4),
                behavior_score=round(float(result.behavior_score), 4),
                integrity_score=round(float(result.integrity_score), 4),
            )
        )

    return ranked


# ---------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------


def rank_candidates(
    ranked_candidates: List[RankedCandidate],
) -> List[RankedCandidate]:
    """Ensure deterministic ranking."""

    ranked_candidates.sort(
        key=lambda x: x.final_score,
        reverse=True,
    )

    for idx, candidate in enumerate(ranked_candidates, start=1):
        candidate.rank = idx

    return ranked_candidates


# ---------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------


def save_rankings(
    rankings: List[RankedCandidate],
    output_path: str,
) -> None:
    """Save rankings CSV."""

    records = [asdict(r) for r in rankings]

    write_csv(
        output_path,
        records,
    )

    logger.info(
        "Rankings written to %s",
        output_path,
    )


def save_report(
    report_path: str,
    stats: RankingStats,
    rankings: List[RankedCandidate],
) -> None:
    """Save ranking report JSON."""

    payload = {
        "timestamp": datetime.now(
            UTC
        ).isoformat(),
        "statistics": asdict(stats),
        "top_10_candidates": [
            asdict(r)
            for r in rankings[:10]
        ],
    }

    write_json(
        report_path,
        payload,
    )

    logger.info(
        "Ranking report written to %s",
        report_path,
    )


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------


def print_summary(
    stats: RankingStats,
    output_path: str,
) -> None:
    """Print execution summary."""

    print("\n" + "=" * 45)
    print("RANKING COMPLETE")
    print("=" * 45)
    print(
        f"Total Candidates      : {stats.total_candidates}"
    )
    print(
        f"Retrieved Candidates  : {stats.retrieved_candidates}"
    )
    print(
        f"Ranked Candidates     : {stats.ranked_candidates}"
    )
    print(
        f"Processing Time (s)   : "
        f"{stats.processing_time_seconds:.2f}"
    )
    print(
        f"Output Path           : {output_path}"
    )
    print("=" * 45)


# ---------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------


def run_pipeline(
    features_path: str,
    embeddings_path: str,
    mapping_path: str,
    job_description_path: str,
    output_path: str,
    report_path: str,
    top_k: int,
) -> RankingStats:
    """
    Execute full ranking pipeline.
    """

    start_time = time.perf_counter()

    features = load_candidate_features(
        features_path
    )

    embeddings = load_embeddings(
        embeddings_path
    )

    mapping = load_candidate_mapping(
        mapping_path
    )

    job_description = (
        load_job_description(
            job_description_path
        )
    )

    candidate_ids = mapping.get(
        "candidate_ids",
        [],
    )

    if len(candidate_ids) != len(
        embeddings
    ):
        raise ValueError(
            "Candidate mapping count "
            "does not match embeddings."
        )

    embedding_generator = (
        EmbeddingGenerator()
    )

    jd_embedding = generate_jd_embedding(
        job_description,
        embedding_generator,
    )

    retrieved = retrieve_candidates(
        candidate_ids=candidate_ids,
        candidate_embeddings=embeddings,
        job_embedding=jd_embedding,
        top_k=top_k,
    )

    retrieved_ids = {
        r.candidate_id
        for r in retrieved
    }

    retrieved_candidates = [
        candidate
        for candidate in features
        if str(
            candidate.get(
                "candidate_id",
                ""
            )
        )
        in retrieved_ids
    ]

    rankings = score_candidates(
        retrieved_candidates,
        job_description,
    )

    rankings = rank_candidates(
        rankings
    )

    save_rankings(
        rankings,
        output_path,
    )

    elapsed = (
        time.perf_counter()
        - start_time
    )

    stats = RankingStats(
        total_candidates=len(
            features
        ),
        retrieved_candidates=len(
            retrieved_candidates
        ),
        ranked_candidates=len(
            rankings
        ),
        processing_time_seconds=round(
            elapsed,
            2,
        ),
    )

    save_report(
        report_path,
        stats,
        rankings,
    )

    print_summary(
        stats,
        output_path,
    )

    return stats


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""

    parser = argparse.ArgumentParser(
        description=(
            "TalentMatch candidate "
            "ranking pipeline."
        )
    )

    parser.add_argument(
    "--features",
    default=r"C:\Users\User\Desktop\Hackathons 2026\INDIA RUNS\candidate_features.parquet",
    help="Path to candidate features parquet.",
    )

    parser.add_argument(
    "--embeddings",
    default=r"C:\Users\User\Desktop\Hackathons 2026\INDIA RUNS\candidate_embeddings.npy",
    help="Path to embeddings npy.",
    )
    
    parser.add_argument(
    "--mapping",
    default=r"C:\Users\User\Desktop\Hackathons 2026\INDIA RUNS\candidate_mapping.json",
    help="Path to candidate mapping.",
    )

    parser.add_argument(
    "--job-description",
    default=r"C:\Users\User\Desktop\Hackathons 2026\INDIA RUNS\job_description.docx",
    help="Path to job description.",
    )
    
    parser.add_argument(
    "--output",
    default=r"C:\Users\User\Desktop\Hackathons 2026\INDIA RUNS\rankings.csv",
    help="Output rankings CSV.",
    )

    parser.add_argument(
    "--report",
    default=r"C:\Users\User\Desktop\Hackathons 2026\INDIA RUNS\ranking_report.json",
    help="Output report JSON.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=500,
        help=(
            "Number of candidates "
            "to retrieve."
        ),
    )

    return parser


def main() -> None:
    """CLI entry point."""

    args = build_arg_parser().parse_args()

    try:
        run_pipeline(
            features_path=args.features,
            embeddings_path=args.embeddings,
            mapping_path=args.mapping,
            job_description_path=args.job_description,
            output_path=args.output,
            report_path=args.report,
            top_k=args.top_k,
        )

    except Exception as exc:
        logger.exception(
            "Ranking pipeline failed."
        )
        raise SystemExit(
            f"Pipeline failed: {exc}"
        ) from exc


def main() -> None:

    if len(sys.argv) == 1:
        args = build_arg_parser().parse_args([])
    else:
        args = build_arg_parser().parse_args()