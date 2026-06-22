"""
app/utils/metrics.py

Centralized metrics, scoring, ranking, similarity, and evaluation utilities
for the TalentMatch AI Candidate Ranking System.

This module provides reusable functionality for:

- Candidate ranking metrics
- Matching metrics
- Similarity metrics
- Recruitment scoring metrics
- Statistical utilities
- Ranking utilities
- Validation helpers

Designed for production usage across:

- semantic_score.py
- skill_score.py
- experience_score.py
- behavior_score.py
- integrity_score.py
- final_ranker.py
- matching_agent.py
- ranking_agent.py
- explanation_agent.py

Python Version
--------------
3.11+

Dependencies
------------
- numpy
- standard library

Author
------
TalentMatch AI Platform
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

try:
    from logger import get_logger
except Exception:
    import logging

    def get_logger(name: str):
        return logging.getLogger(name)

try:
    import constants as C
except Exception:
    class C:
        SCORE_MIN = 0.0
        SCORE_MAX = 100.0

        STRONG_MATCH_THRESHOLD = 90.0
        GOOD_MATCH_THRESHOLD = 75.0
        MODERATE_MATCH_THRESHOLD = 60.0

        LOW_RISK = "Low Risk"
        MODERATE_RISK = "Moderate Risk"
        ELEVATED_RISK = "Elevated Risk"
        HIGH_RISK = "High Risk"


logger = get_logger(__name__)


# ============================================================================
# Dataclasses
# ============================================================================


@dataclass(slots=True)
class MetricResult:
    """
    Generic metric result.

    Attributes
    ----------
    metric_name : str
        Name of the metric.
    value : float
        Metric value.
    metadata : Dict[str, Any]
        Additional metadata.
    """

    metric_name: str
    value: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SimilarityResult:
    """
    Similarity calculation result.

    Attributes
    ----------
    similarity_type : str
    score : float
    """

    similarity_type: str
    score: float


@dataclass(slots=True)
class RankingResult:
    """
    Ranking utility result.

    Attributes
    ----------
    candidate_id : str
    score : float
    rank : int
    percentile : float
    """

    candidate_id: str
    score: float
    rank: int
    percentile: float


# ============================================================================
# Validation Utilities
# ============================================================================


def validate_score(score: float) -> bool:
    """
    Validate score range.

    Parameters
    ----------
    score : float

    Returns
    -------
    bool
    """
    return C.SCORE_MIN <= score <= C.SCORE_MAX


def validate_probability(value: float) -> bool:
    """
    Validate probability range.

    Parameters
    ----------
    value : float

    Returns
    -------
    bool
    """
    return 0.0 <= value <= 1.0


def validate_weights(weights: Sequence[float]) -> bool:
    """
    Validate weight vector sums to 1.0.

    Parameters
    ----------
    weights : Sequence[float]

    Returns
    -------
    bool
    """
    return math.isclose(sum(weights), 1.0, rel_tol=1e-6)


# ============================================================================
# Statistical Utilities
# ============================================================================


def mean(values: Sequence[float]) -> float:
    """Compute mean."""
    return float(np.mean(values)) if values else 0.0


def median(values: Sequence[float]) -> float:
    """Compute median."""
    return float(np.median(values)) if values else 0.0


def variance(values: Sequence[float]) -> float:
    """Compute variance."""
    return float(np.var(values)) if values else 0.0


def std_dev(values: Sequence[float]) -> float:
    """Compute standard deviation."""
    return float(np.std(values)) if values else 0.0


def percentile(values: Sequence[float], q: float) -> float:
    """
    Compute percentile.

    Parameters
    ----------
    values : Sequence[float]
    q : float

    Returns
    -------
    float
    """
    if not values:
        return 0.0

    return float(np.percentile(values, q))


def min_max_scale(
    values: Sequence[float]
) -> List[float]:
    """
    Min-max scaling.

    Returns
    -------
    List[float]
    """
    if not values:
        return []

    arr = np.asarray(values, dtype=float)

    minimum = np.min(arr)
    maximum = np.max(arr)

    if math.isclose(maximum, minimum):
        return [0.0] * len(arr)

    scaled = (arr - minimum) / (maximum - minimum)
    return scaled.tolist()


def z_score_normalization(
    values: Sequence[float]
) -> List[float]:
    """
    Z-score normalization.

    Returns
    -------
    List[float]
    """
    if not values:
        return []

    arr = np.asarray(values, dtype=float)

    std = np.std(arr)

    if math.isclose(std, 0.0):
        return [0.0] * len(arr)

    normalized = (arr - np.mean(arr)) / std

    return normalized.tolist()


# ============================================================================
# Score Utilities
# ============================================================================


def normalize_score(
    score: float,
    minimum: float = 0.0,
    maximum: float = 100.0,
) -> float:
    """
    Normalize score to 0-100.

    Parameters
    ----------
    score : float
    minimum : float
    maximum : float

    Returns
    -------
    float
    """
    if math.isclose(maximum, minimum):
        return 0.0

    normalized = (
        (score - minimum)
        / (maximum - minimum)
    ) * 100.0

    return float(np.clip(normalized, 0.0, 100.0))


def scale_score(
    score: float,
    source_min: float,
    source_max: float,
    target_min: float,
    target_max: float,
) -> float:
    """
    Scale score between arbitrary ranges.
    """
    if math.isclose(source_max, source_min):
        return target_min

    scaled = (
        (score - source_min)
        / (source_max - source_min)
    )

    return (
        scaled * (target_max - target_min)
        + target_min
    )


def weighted_score(
    scores: Sequence[float],
    weights: Sequence[float],
) -> float:
    """
    Compute weighted score.

    Parameters
    ----------
    scores : Sequence[float]
    weights : Sequence[float]

    Returns
    -------
    float
    """
    if not scores or not weights:
        return 0.0

    if len(scores) != len(weights):
        raise ValueError(
            "Scores and weights must have same length."
        )

    if not validate_weights(weights):
        raise ValueError(
            "Weights must sum to 1.0."
        )

    score = np.dot(
        np.asarray(scores, dtype=float),
        np.asarray(weights, dtype=float),
    )

    return float(score)


def percentile_rank(
    score: float,
    all_scores: Sequence[float],
) -> float:
    """
    Compute percentile rank.

    Returns
    -------
    float
    """
    if not all_scores:
        return 0.0

    count = sum(
        value <= score
        for value in all_scores
    )

    return round(
        (count / len(all_scores)) * 100.0,
        2,
    )


# ============================================================================
# Similarity Metrics
# ============================================================================


def cosine_similarity(
    vector_a: Sequence[float],
    vector_b: Sequence[float],
) -> float:
    """
    Compute cosine similarity.

    Returns
    -------
    float
    """
    a = np.asarray(vector_a, dtype=float)
    b = np.asarray(vector_b, dtype=float)

    if a.size == 0 or b.size == 0:
        return 0.0

    denominator = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    if math.isclose(denominator, 0.0):
        return 0.0

    similarity = np.dot(a, b) / denominator

    return float(np.clip(similarity, -1.0, 1.0))


def jaccard_similarity(
    set_a: Iterable[Any],
    set_b: Iterable[Any],
) -> float:
    """
    Compute Jaccard similarity.
    """
    a = set(set_a)
    b = set(set_b)

    union = a | b

    if not union:
        return 0.0

    return len(a & b) / len(union)


def overlap_coefficient(
    set_a: Iterable[Any],
    set_b: Iterable[Any],
) -> float:
    """
    Compute overlap coefficient.
    """
    a = set(set_a)
    b = set(set_b)

    minimum = min(len(a), len(b))

    if minimum == 0:
        return 0.0

    return len(a & b) / minimum


def dice_coefficient(
    set_a: Iterable[Any],
    set_b: Iterable[Any],
) -> float:
    """
    Compute Sørensen-Dice coefficient.
    """
    a = set(set_a)
    b = set(set_b)

    denominator = len(a) + len(b)

    if denominator == 0:
        return 0.0

    return (
        2.0 * len(a & b)
    ) / denominator


# ============================================================================
# Matching Metrics
# ============================================================================


def precision(
    true_positive: int,
    false_positive: int,
) -> float:
    """
    Precision metric.
    """
    denominator = (
        true_positive
        + false_positive
    )

    if denominator == 0:
        return 0.0

    return true_positive / denominator


def recall(
    true_positive: int,
    false_negative: int,
) -> float:
    """
    Recall metric.
    """
    denominator = (
        true_positive
        + false_negative
    )

    if denominator == 0:
        return 0.0

    return true_positive / denominator


def f1_score(
    precision_value: float,
    recall_value: float,
) -> float:
    """
    F1 score.
    """
    denominator = (
        precision_value
        + recall_value
    )

    if denominator == 0:
        return 0.0

    return (
        2
        * precision_value
        * recall_value
    ) / denominator


def accuracy(
    true_positive: int,
    true_negative: int,
    false_positive: int,
    false_negative: int,
) -> float:
    """
    Accuracy metric.
    """
    total = (
        true_positive
        + true_negative
        + false_positive
        + false_negative
    )

    if total == 0:
        return 0.0

    return (
        true_positive
        + true_negative
    ) / total


def coverage_score(
    matched_items: int,
    total_items: int,
) -> float:
    """
    Coverage score.

    Returns
    -------
    float
        Percentage.
    """
    if total_items <= 0:
        return 0.0

    return (
        matched_items
        / total_items
    ) * 100.0


def overlap_score(
    items_a: Iterable[Any],
    items_b: Iterable[Any],
) -> float:
    """
    Overlap score.
    """
    return (
        jaccard_similarity(items_a, items_b)
        * 100.0
    )


# ============================================================================
# Recruitment Metrics
# ============================================================================


def skill_match_percentage(
    required_skills: Sequence[str],
    candidate_skills: Sequence[str],
) -> float:
    """
    Skill match percentage.
    """
    if not required_skills:
        return 0.0

    required = {
        skill.lower()
        for skill in required_skills
    }

    candidate = {
        skill.lower()
        for skill in candidate_skills
    }

    return (
        len(required & candidate)
        / len(required)
    ) * 100.0


def experience_match_score(
    required_years: float,
    candidate_years: float,
) -> float:
    """
    Experience match score.
    """
    if required_years <= 0:
        return 100.0

    ratio = (
        candidate_years
        / required_years
    )

    return float(
        np.clip(
            ratio * 100.0,
            0.0,
            100.0,
        )
    )


def education_match_score(
    required: Sequence[str],
    candidate: Sequence[str],
) -> float:
    """
    Education match score.
    """
    return skill_match_percentage(
        required,
        candidate,
    )


def certification_match_score(
    required: Sequence[str],
    candidate: Sequence[str],
) -> float:
    """
    Certification match score.
    """
    return skill_match_percentage(
        required,
        candidate,
    )


def behavioral_alignment_score(
    behavior_score: float,
) -> float:
    """
    Normalize behavioral score.
    """
    return float(
        np.clip(
            behavior_score,
            0.0,
            100.0,
        )
    )


def integrity_score_normalization(
    integrity_score: float,
) -> float:
    """
    Normalize integrity score.
    """
    return float(
        np.clip(
            integrity_score,
            0.0,
            100.0,
        )
    )


# ============================================================================
# Ranking Utilities
# ============================================================================


def assign_ranks(
    candidates: Sequence[
        Tuple[str, float]
    ],
    tie_handling: str = "dense",
) -> List[RankingResult]:
    """
    Assign ranks.

    Parameters
    ----------
    candidates : Sequence[Tuple[str, float]]
    tie_handling : str

    Returns
    -------
    List[RankingResult]
    """
    sorted_candidates = sorted(
        candidates,
        key=lambda x: x[1],
        reverse=True,
    )

    all_scores = [
        score
        for _, score in sorted_candidates
    ]

    results: List[RankingResult] = []

    current_rank = 1
    previous_score = None

    for index, (
        candidate_id,
        score,
    ) in enumerate(sorted_candidates):

        if (
            tie_handling == "dense"
            and previous_score is not None
            and not math.isclose(
                score,
                previous_score,
            )
        ):
            current_rank += 1

        elif (
            tie_handling == "ordinal"
        ):
            current_rank = index + 1

        results.append(
            RankingResult(
                candidate_id=candidate_id,
                score=score,
                rank=current_rank,
                percentile=percentile_rank(
                    score,
                    all_scores,
                ),
            )
        )

        previous_score = score

    return results


def top_k(
    candidates: Sequence[
        Tuple[str, float]
    ],
    k: int,
) -> List[Tuple[str, float]]:
    """
    Return top-k candidates.
    """
    return sorted(
        candidates,
        key=lambda x: x[1],
        reverse=True,
    )[:k]


def percentile_bucket(
    percentile_value: float,
) -> str:
    """
    Convert percentile into bucket.
    """
    if percentile_value >= 90:
        return "Top 10%"

    if percentile_value >= 75:
        return "Top 25%"

    if percentile_value >= 50:
        return "Top 50%"

    return "Below Median"


# ============================================================================
# Public Exports
# ============================================================================

__all__ = [
    "MetricResult",
    "SimilarityResult",
    "RankingResult",
    "validate_score",
    "validate_probability",
    "validate_weights",
    "mean",
    "median",
    "variance",
    "std_dev",
    "percentile",
    "min_max_scale",
    "z_score_normalization",
    "normalize_score",
    "scale_score",
    "weighted_score",
    "percentile_rank",
    "cosine_similarity",
    "jaccard_similarity",
    "overlap_coefficient",
    "dice_coefficient",
    "precision",
    "recall",
    "f1_score",
    "accuracy",
    "coverage_score",
    "overlap_score",
    "skill_match_percentage",
    "experience_match_score",
    "education_match_score",
    "certification_match_score",
    "behavioral_alignment_score",
    "integrity_score_normalization",
    "assign_ranks",
    "top_k",
    "percentile_bucket",
]


# ============================================================================
# Demonstration
# ============================================================================

if __name__ == "__main__":

    print("\n=== COSINE SIMILARITY ===")
    v1 = [1, 2, 3]
    v2 = [1, 2, 4]

    print(
        round(
            cosine_similarity(v1, v2),
            4,
        )
    )

    print("\n=== JACCARD SIMILARITY ===")
    print(
        round(
            jaccard_similarity(
                {"python", "aws"},
                {"python", "docker"},
            ),
            4,
        )
    )

    print("\n=== PRECISION / RECALL / F1 ===")

    p = precision(80, 20)
    r = recall(80, 10)
    f = f1_score(p, r)

    print("Precision:", round(p, 3))
    print("Recall:", round(r, 3))
    print("F1:", round(f, 3))

    print("\n=== WEIGHTED CANDIDATE SCORE ===")

    candidate_score = weighted_score(
        [92, 88, 84],
        [0.4, 0.4, 0.2],
    )

    print(
        "Final Score:",
        round(candidate_score, 2)
    )

    print("\n=== PERCENTILE RANKING ===")

    scores = [95, 90, 85, 70, 65]

    print(
        percentile_rank(
            90,
            scores,
        )
    )

    print("\n=== RANKING ===")

    ranking = assign_ranks(
        [
            ("C001", 95),
            ("C002", 92),
            ("C003", 92),
            ("C004", 81),
        ]
    )

    for row in ranking:
        print(row)

    print("\n=== SCORE NORMALIZATION ===")

    print(
        normalize_score(
            score=75,
            minimum=50,
            maximum=100,
        )
    )

    print("\n=== RECRUITMENT METRICS ===")

    print(
        "Skill Match:",
        round(
            skill_match_percentage(
                ["python", "aws", "docker"],
                ["python", "aws"],
            ),
            2,
        )
    )

    print(
        "Experience Match:",
        round(
            experience_match_score(
                5,
                7,
            ),
            2,
        )
    )

    print("\n=== STATISTICS ===")

    sample_scores = [
        95,
        92,
        88,
        84,
        75,
    ]

    print(
        {
            "mean": mean(sample_scores),
            "median": median(sample_scores),
            "variance": variance(sample_scores),
            "std": std_dev(sample_scores),
        }
    )

    print("\n=== DONE ===")