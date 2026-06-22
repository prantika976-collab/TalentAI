"""
app/core/constants.py

Centralized application constants for the TalentMatch AI Candidate
Ranking System.

This module serves as the single source of truth for configuration-
independent constants used throughout the platform.

The constants defined here are intentionally immutable and should
be imported by other modules instead of hardcoding values.

Examples:
    from app.core.constants import APP_NAME
    from app.core.constants import MATCHING_WEIGHTS
    from app.core.constants import STRONG_MATCH_THRESHOLD

Sections:
    - Application Metadata
    - Dataset Constants
    - Embedding Constants
    - Matching Constants
    - Recommendation Thresholds
    - Risk Levels
    - Interview Recommendations
    - Validation Constants
    - File Type Constants
    - Logging Constants
    - Environment Variable Constants
    - Utility Collections
"""

from __future__ import annotations

import logging
from typing import Final

logger = logging.getLogger(__name__)

# ============================================================================
# Application Metadata
# ============================================================================

APP_NAME: Final[str] = "TalentMatch AI"

APP_VERSION: Final[str] = "1.0.0"

APP_DESCRIPTION: Final[str] = (
    "AI-powered recruiter intelligence platform for candidate "
    "retrieval, matching, validation, ranking, and explanation."
)

APP_AUTHOR: Final[str] = "TalentMatch Engineering"

APP_LICENSE: Final[str] = "Proprietary"

# ============================================================================
# Dataset Constants
# ============================================================================

CANDIDATE_DATASET_FILENAME: Final[str] = "candidates.jsonl"

JOB_DATASET_FILENAME: Final[str] = "jobs.jsonl"

SUBMISSION_FILENAME: Final[str] = "submission.csv"

RANKING_OUTPUT_FILENAME: Final[str] = "candidate_rankings.csv"

EXPLANATION_OUTPUT_FILENAME: Final[str] = "candidate_explanations.json"

EMBEDDINGS_FILENAME: Final[str] = "embeddings.npy"

VECTOR_STORE_FILENAME: Final[str] = "candidate_vectors.pkl"

# ============================================================================
# Embedding Constants
# ============================================================================

DEFAULT_EMBEDDING_MODEL: Final[str] = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

DEFAULT_EMBEDDING_DIMENSION: Final[int] = 384

DEFAULT_SIMILARITY_THRESHOLD: Final[float] = 0.30

HIGH_SIMILARITY_THRESHOLD: Final[float] = 0.75

VERY_HIGH_SIMILARITY_THRESHOLD: Final[float] = 0.90

DEFAULT_TOP_K_RESULTS: Final[int] = 20

DEFAULT_RETRIEVAL_TOP_K: Final[int] = 100

DEFAULT_SEMANTIC_SEARCH_TOP_K: Final[int] = 500

MAX_CANDIDATE_POOL_SIZE: Final[int] = 100_000

# ============================================================================
# Matching Constants
# ============================================================================

SEMANTIC_WEIGHT: Final[float] = 0.30

SKILL_WEIGHT: Final[float] = 0.30

EXPERIENCE_WEIGHT: Final[float] = 0.20

BEHAVIOR_WEIGHT: Final[float] = 0.10

INTEGRITY_WEIGHT: Final[float] = 0.10

MATCHING_WEIGHTS: Final[dict[str, float]] = {
    "semantic": SEMANTIC_WEIGHT,
    "skill": SKILL_WEIGHT,
    "experience": EXPERIENCE_WEIGHT,
    "behavior": BEHAVIOR_WEIGHT,
    "integrity": INTEGRITY_WEIGHT,
}

# ============================================================================
# Recommendation Thresholds
# ============================================================================

STRONG_MATCH_THRESHOLD: Final[float] = 90.0

GOOD_MATCH_THRESHOLD: Final[float] = 75.0

MODERATE_MATCH_THRESHOLD: Final[float] = 60.0

WEAK_MATCH_THRESHOLD: Final[float] = 0.0

STRONG_MATCH_LABEL: Final[str] = "Strong Match"

GOOD_MATCH_LABEL: Final[str] = "Good Match"

MODERATE_MATCH_LABEL: Final[str] = "Moderate Match"

WEAK_MATCH_LABEL: Final[str] = "Weak Match"

# ============================================================================
# Risk Levels
# ============================================================================

LOW_RISK_THRESHOLD: Final[float] = 90.0

MODERATE_RISK_THRESHOLD: Final[float] = 75.0

ELEVATED_RISK_THRESHOLD: Final[float] = 60.0

HIGH_RISK_THRESHOLD: Final[float] = 0.0

LOW_RISK_LABEL: Final[str] = "Low Risk"

MODERATE_RISK_LABEL: Final[str] = "Moderate Risk"

ELEVATED_RISK_LABEL: Final[str] = "Elevated Risk"

HIGH_RISK_LABEL: Final[str] = "High Risk"

# ============================================================================
# Interview Recommendations
# ============================================================================

FAST_TRACK_INTERVIEW: Final[str] = "Fast-track Interview"

STANDARD_INTERVIEW: Final[str] = "Standard Interview"

ADDITIONAL_SCREENING: Final[str] = "Additional Screening"

HOLD_FOR_REVIEW: Final[str] = "Hold For Review"

# ============================================================================
# Validation Constants
# ============================================================================

DEFAULT_HONEYPOT_THRESHOLD: Final[float] = 50.0

DEFAULT_ANOMALY_THRESHOLD: Final[float] = 50.0

DEFAULT_PROFILE_COMPLETENESS_THRESHOLD: Final[float] = 60.0

HIGH_PROFILE_COMPLETENESS_THRESHOLD: Final[float] = 85.0

LOW_PROFILE_COMPLETENESS_THRESHOLD: Final[float] = 40.0

MAX_SCORE: Final[float] = 100.0

MIN_SCORE: Final[float] = 0.0

# ============================================================================
# File Types
# ============================================================================

FILE_TYPE_JSON: Final[str] = "json"

FILE_TYPE_JSONL: Final[str] = "jsonl"

FILE_TYPE_CSV: Final[str] = "csv"

FILE_TYPE_PARQUET: Final[str] = "parquet"

FILE_TYPE_NPY: Final[str] = "npy"

FILE_TYPE_YAML: Final[str] = "yaml"

SUPPORTED_FILE_TYPES: Final[tuple[str, ...]] = (
    FILE_TYPE_JSON,
    FILE_TYPE_JSONL,
    FILE_TYPE_CSV,
    FILE_TYPE_PARQUET,
    FILE_TYPE_NPY,
    FILE_TYPE_YAML,
)

# ============================================================================
# Logging Constants
# ============================================================================

DEFAULT_LOG_LEVEL: Final[str] = "INFO"

DEFAULT_LOG_FORMAT: Final[str] = (
    "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

DEBUG_LOG_LEVEL: Final[str] = "DEBUG"

WARNING_LOG_LEVEL: Final[str] = "WARNING"

ERROR_LOG_LEVEL: Final[str] = "ERROR"

CRITICAL_LOG_LEVEL: Final[str] = "CRITICAL"

# ============================================================================
# Environment Variables
# ============================================================================

ENV_PREFIX: Final[str] = "TALENTMATCH_"

ENV_API_PORT: Final[str] = "TALENTMATCH_API_PORT"

ENV_DEBUG: Final[str] = "TALENTMATCH_DEBUG"

ENV_TOP_K_RESULTS: Final[str] = "TALENTMATCH_TOP_K_RESULTS"

ENV_MAX_CANDIDATES: Final[str] = "TALENTMATCH_MAX_CANDIDATES"

ENV_SIMILARITY_THRESHOLD: Final[str] = (
    "TALENTMATCH_SIMILARITY_THRESHOLD"
)

ENV_EMBEDDING_MODEL_NAME: Final[str] = (
    "TALENTMATCH_EMBEDDING_MODEL_NAME"
)

ENV_ANOMALY_THRESHOLD: Final[str] = (
    "TALENTMATCH_ANOMALY_THRESHOLD"
)

ENV_HONEYPOT_THRESHOLD: Final[str] = (
    "TALENTMATCH_HONEYPOT_THRESHOLD"
)

SUPPORTED_ENV_VARS: Final[tuple[str, ...]] = (
    ENV_API_PORT,
    ENV_DEBUG,
    ENV_TOP_K_RESULTS,
    ENV_MAX_CANDIDATES,
    ENV_SIMILARITY_THRESHOLD,
    ENV_EMBEDDING_MODEL_NAME,
    ENV_ANOMALY_THRESHOLD,
    ENV_HONEYPOT_THRESHOLD,
)

# ============================================================================
# Utility Collections
# ============================================================================

SUPPORTED_RECOMMENDATION_LABELS: Final[tuple[str, ...]] = (
    STRONG_MATCH_LABEL,
    GOOD_MATCH_LABEL,
    MODERATE_MATCH_LABEL,
    WEAK_MATCH_LABEL,
)

SUPPORTED_RISK_LABELS: Final[tuple[str, ...]] = (
    LOW_RISK_LABEL,
    MODERATE_RISK_LABEL,
    ELEVATED_RISK_LABEL,
    HIGH_RISK_LABEL,
)

SUPPORTED_INTERVIEW_RECOMMENDATIONS: Final[tuple[str, ...]] = (
    FAST_TRACK_INTERVIEW,
    STANDARD_INTERVIEW,
    ADDITIONAL_SCREENING,
    HOLD_FOR_REVIEW,
)

SUPPORTED_OUTPUT_FORMATS: Final[tuple[str, ...]] = (
    FILE_TYPE_JSON,
    FILE_TYPE_CSV,
    FILE_TYPE_JSONL,
)

SUPPORTED_SENIORITY_LEVELS: Final[tuple[str, ...]] = (
    "Intern",
    "Junior",
    "Mid",
    "Senior",
    "Lead",
    "Principal",
    "Manager",
    "Director",
)

SUPPORTED_SCORE_COMPONENTS: Final[tuple[str, ...]] = (
    "semantic_score",
    "skill_score",
    "experience_score",
    "behavior_score",
    "integrity_score",
)

# ============================================================================
# Public API
# ============================================================================

__all__ = [
    "APP_NAME",
    "APP_VERSION",
    "APP_DESCRIPTION",
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_EMBEDDING_DIMENSION",
    "DEFAULT_SIMILARITY_THRESHOLD",
    "DEFAULT_TOP_K_RESULTS",
    "MATCHING_WEIGHTS",
    "SUPPORTED_FILE_TYPES",
    "SUPPORTED_ENV_VARS",
    "SUPPORTED_RECOMMENDATION_LABELS",
    "SUPPORTED_RISK_LABELS",
    "SUPPORTED_OUTPUT_FORMATS",
]

# ============================================================================
# Helper Functions
# ============================================================================


def get_matching_weights() -> dict[str, float]:
    """
    Return a copy of matching weights.

    Returns:
        Dictionary containing all matching weights.
    """
    return dict(MATCHING_WEIGHTS)


def get_application_metadata() -> dict[str, str]:
    """
    Return application metadata.

    Returns:
        Metadata dictionary.
    """
    return {
        "name": APP_NAME,
        "version": APP_VERSION,
        "description": APP_DESCRIPTION,
        "author": APP_AUTHOR,
        "license": APP_LICENSE,
    }


def get_supported_formats() -> tuple[str, ...]:
    """
    Return supported output formats.

    Returns:
        Tuple of supported formats.
    """
    return SUPPORTED_OUTPUT_FORMATS


# ============================================================================
# Main Demonstration
# ============================================================================

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format=DEFAULT_LOG_FORMAT,
    )

    print("\n=== TALENTMATCH AI CONSTANTS ===\n")

    print("Application:")
    print(f"Name: {APP_NAME}")
    print(f"Version: {APP_VERSION}")
    print(f"Description: {APP_DESCRIPTION}")

    print("\nEmbedding:")
    print(f"Model: {DEFAULT_EMBEDDING_MODEL}")
    print(f"Dimension: {DEFAULT_EMBEDDING_DIMENSION}")
    print(f"Similarity Threshold: {DEFAULT_SIMILARITY_THRESHOLD}")

    print("\nMatching Weights:")
    for key, value in MATCHING_WEIGHTS.items():
        print(f"  {key}: {value}")

    print("\nRecommendations:")
    for label in SUPPORTED_RECOMMENDATION_LABELS:
        print(f"  - {label}")

    print("\nRisk Levels:")
    for label in SUPPORTED_RISK_LABELS:
        print(f"  - {label}")

    print("\nSupported File Types:")
    for file_type in SUPPORTED_FILE_TYPES:
        print(f"  - {file_type}")

    print("\nEnvironment Variables:")
    for env_var in SUPPORTED_ENV_VARS:
        print(f"  - {env_var}")

    print("\nMetadata Dictionary:")
    print(get_application_metadata())