"""
ranking_service.py

Service layer for orchestrating candidate ranking within the
TalentMatch AI Candidate Ranking System.

Purpose
-------
Acts as the application/service layer between:

- API Layer (routes.py)
- Ranking Engine (final_ranker.py)

Responsibilities
----------------
- Candidate ranking orchestration
- Single candidate scoring
- Top-K retrieval
- Ranking statistics generation
- Error handling and logging

Author
------
Senior AI Backend Engineer
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from statistics import mean, median
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from final_ranker import (
        FinalRanker,
        FinalRankResult,
    )
except ImportError:
    try:
        from app.ranking.final_ranker import (
            FinalRanker,
            FinalRankResult,
        )
    except ImportError:
        FinalRanker = None
        FinalRankResult = Any


# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------

logger = logging.getLogger(__name__)

if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(name)s | "
            "%(message)s"
        ),
    )


# ---------------------------------------------------------------------
# Service Result Model
# ---------------------------------------------------------------------


@dataclass(slots=True)
class RankingServiceResult:
    """
    Wrapper result returned by RankingService.

    Attributes
    ----------
    results : List[Any]
        Ranked candidate results.

    statistics : Dict[str, float]
        Aggregate ranking statistics.
    """

    results: List[Any]
    statistics: Dict[str, float]


# ---------------------------------------------------------------------
# Ranking Service
# ---------------------------------------------------------------------


class RankingService:
    """
    Service layer responsible for orchestrating
    candidate ranking operations.

    This class wraps FinalRanker and provides
    application-level APIs for ranking,
    filtering, and statistics generation.
    """

    def __init__(
        self,
        final_ranker: Optional[
            FinalRanker
        ] = None,
    ) -> None:
        """
        Initialize RankingService.

        Parameters
        ----------
        final_ranker : FinalRanker | None
            Optional ranking engine instance.
        """

        if final_ranker is not None:
            self.final_ranker = final_ranker

        else:
            if FinalRanker is None:
                raise ImportError(
                    "FinalRanker could not "
                    "be imported."
                )

            self.final_ranker = (
                FinalRanker()
            )

    # -----------------------------------------------------------------
    # Ranking APIs
    # -----------------------------------------------------------------

    def rank_candidates(
        self,
        candidates: List[Any],
        job_description: str,
        top_k: int = 20,
    ) -> List[Any]:
        """
        Rank candidates against a job description.

        Parameters
        ----------
        candidates : List[Any]

        job_description : str

        top_k : int

        Returns
        -------
        List[Any]
            Ranked candidates.
        """

        try:
            self._validate_job_description(
                job_description
            )

            if not candidates:
                logger.warning(
                    "No candidates supplied."
                )
                return []

            logger.info(
                "Ranking %s candidates.",
                len(candidates),
            )

            ranked_results = (
                self.final_ranker
                .rank_candidates(
                    candidates=
                    candidates,
                    job_description=
                    job_description,
                )
            )

            ranked_results = sorted(
                ranked_results,
                key=lambda x:
                getattr(
                    x,
                    "final_score",
                    0.0,
                ),
                reverse=True,
            )

            return ranked_results[
                : max(
                    1,
                    top_k,
                )
            ]

        except Exception as exc:
            logger.exception(
                "Candidate ranking failed."
            )

            raise RuntimeError(
                "Failed to rank "
                "candidates."
            ) from exc

    def rank_candidate(
        self,
        candidate: Any,
        job_description: str,
    ) -> Any:
        """
        Rank a single candidate.

        Parameters
        ----------
        candidate : Any

        job_description : str

        Returns
        -------
        Any
            Candidate ranking result.
        """

        try:
            self._validate_job_description(
                job_description
            )

            logger.info(
                "Ranking single candidate."
            )

            result = (
                self.final_ranker
                .score_candidate(
                    candidate=
                    candidate,
                    job_description=
                    job_description,
                )
            )

            return result

        except Exception as exc:
            logger.exception(
                "Single candidate "
                "ranking failed."
            )

            raise RuntimeError(
                "Failed to rank "
                "candidate."
            ) from exc

    def get_top_candidates(
        self,
        candidates: List[Any],
        job_description: str,
        top_k: int = 20,
    ) -> List[Any]:
        """
        Retrieve top-ranked candidates.

        Parameters
        ----------
        candidates : List[Any]

        job_description : str

        top_k : int

        Returns
        -------
        List[Any]
        """

        try:
            ranked = (
                self.rank_candidates(
                    candidates=
                    candidates,
                    job_description=
                    job_description,
                    top_k=
                    top_k,
                )
            )

            return ranked[:top_k]

        except Exception as exc:
            logger.exception(
                "Top candidate retrieval "
                "failed."
            )

            raise RuntimeError(
                "Failed to retrieve "
                "top candidates."
            ) from exc

    # -----------------------------------------------------------------
    # Statistics
    # -----------------------------------------------------------------

    def get_ranking_statistics(
        self,
        ranking_results:
        List[Any],
    ) -> Dict[str, float]:
        """
        Compute ranking statistics.

        Parameters
        ----------
        ranking_results : List[Any]

        Returns
        -------
        Dict[str, float]
        """

        try:
            if not ranking_results:
                return {
                    "mean_score": 0.0,
                    "median_score": 0.0,
                    "max_score": 0.0,
                    "min_score": 0.0,
                    "std_score": 0.0,
                }

            scores = [
                float(
                    getattr(
                        result,
                        "final_score",
                        0.0,
                    )
                )
                for result
                in ranking_results
            ]

            return {
                "mean_score":
                round(
                    mean(scores),
                    4,
                ),
                "median_score":
                round(
                    median(scores),
                    4,
                ),
                "max_score":
                round(
                    max(scores),
                    4,
                ),
                "min_score":
                round(
                    min(scores),
                    4,
                ),
                "std_score":
                round(
                    float(
                        np.std(
                            scores
                        )
                    ),
                    4,
                ),
            }

        except Exception as exc:
            logger.exception(
                "Statistics generation "
                "failed."
            )

            raise RuntimeError(
                "Failed to generate "
                "ranking statistics."
            ) from exc

    # -----------------------------------------------------------------
    # Composite API
    # -----------------------------------------------------------------

    def rank_candidates_with_statistics(
        self,
        candidates: List[Any],
        job_description: str,
        top_k: int = 20,
    ) -> RankingServiceResult:
        """
        Rank candidates and return
        accompanying statistics.

        Parameters
        ----------
        candidates : List[Any]

        job_description : str

        top_k : int

        Returns
        -------
        RankingServiceResult
        """

        results = (
            self.rank_candidates(
                candidates=
                candidates,
                job_description=
                job_description,
                top_k=top_k,
            )
        )

        stats = (
            self
            .get_ranking_statistics(
                results
            )
        )

        return RankingServiceResult(
            results=results,
            statistics=stats,
        )

    # -----------------------------------------------------------------
    # Validation
    # -----------------------------------------------------------------

    @staticmethod
    def _validate_job_description(
        job_description: str,
    ) -> None:
        """
        Validate job description.
        """

        if (
            not isinstance(
                job_description,
                str,
            )
            or not job_description
            .strip()
        ):
            raise ValueError(
                "Job description "
                "cannot be empty."
            )


# ---------------------------------------------------------------------
# Example Usage
# ---------------------------------------------------------------------

if __name__ == "__main__":

    class MockResult:
        """
        Mock ranking result.
        """

        def __init__(
            self,
            candidate_id: str,
            score: float,
        ) -> None:

            self.candidate_id = (
                candidate_id
            )

            self.final_score = score

            self.rank = 0

    class MockFinalRanker:
        """
        Mock ranking engine.
        """

        def score_candidate(
            self,
            candidate: Dict[
                str,
                Any,
            ],
            job_description: str,
        ) -> MockResult:

            score = float(
                candidate.get(
                    "score",
                    0,
                )
            )

            return MockResult(
                candidate[
                    "candidate_id"
                ],
                score,
            )

        def rank_candidates(
            self,
            candidates:
            List[
                Dict[
                    str,
                    Any,
                ]
            ],
            job_description:
            str,
        ) -> List[
            MockResult
        ]:

            results = [
                self.score_candidate(
                    candidate,
                    job_description,
                )
                for candidate
                in candidates
            ]

            results.sort(
                key=lambda x:
                x.final_score,
                reverse=True,
            )

            for rank, result in enumerate(
                results,
                start=1,
            ):
                result.rank = rank

            return results

    sample_candidates = [
        {
            "candidate_id":
            "C001",
            "score": 92,
        },
        {
            "candidate_id":
            "C002",
            "score": 78,
        },
        {
            "candidate_id":
            "C003",
            "score": 96,
        },
        {
            "candidate_id":
            "C004",
            "score": 88,
        },
    ]

    sample_jd = """
    Senior Backend Engineer
    Python
    FastAPI
    PostgreSQL
    AWS
    Docker
    """

    service = RankingService(
        final_ranker=
        MockFinalRanker()
    )

    ranked = (
        service.rank_candidates(
            candidates=
            sample_candidates,
            job_description=
            sample_jd,
            top_k=10,
        )
    )

    print(
        "\n=== RANKING RESULTS ===\n"
    )

    for result in ranked:

        print(
            f"Rank={result.rank} | "
            f"ID={result.candidate_id} | "
            f"Score={result.final_score:.2f}"
        )

    print(
        "\n=== STATISTICS ===\n"
    )

    stats = (
        service
        .get_ranking_statistics(
            ranked
        )
    )

    for key, value in stats.items():

        print(
            f"{key}: {value}"
        )