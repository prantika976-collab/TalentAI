"""
ranking_agent.py

TalentMatch AI Candidate Ranking System

Purpose:
    Produce a recruiter-ready ranked shortlist from candidate matching results.

Pipeline:
    JD Agent
        ↓
    Candidate Agent
        ↓
    Matching Agent
        ↓
    Ranking Agent
        ↓
    Final Ranked Candidate List

Requirements:
    - Python 3.11+
    - Dataclasses with slots=True
    - Type hints throughout
    - Structured logging
    - NumPy statistics
    - Rich docstrings
    - No external APIs
    - Fully standalone
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


# ---------------------------------------------------------------------
# Result Models
# ---------------------------------------------------------------------


@dataclass(slots=True)
class RankedCandidate:
    """
    Recruiter-facing ranked candidate result.
    """

    candidate_id: str
    candidate_name: str
    rank: int
    final_score: float
    confidence_score: float
    recommendation: str
    strengths: List[str]
    weaknesses: List[str]


@dataclass(slots=True)
class RankingResult:
    """
    Final ranking output.
    """

    ranked_candidates: List[RankedCandidate]
    total_candidates: int
    ranking_confidence: float


# ---------------------------------------------------------------------
# Ranking Agent
# ---------------------------------------------------------------------


class RankingAgent:
    """
    Produces final recruiter-ready rankings from matching results.

    Expected MatchingResult structure:

    {
        "match": {
            "candidate_id": "...",
            "candidate_name": "...",
            "match_score": 88.0,
            "recommendation": "...",
            "strengths": [...],
            "weaknesses": [...]
        },
        "confidence_score": 90.0
    }

    Compatible with matching_agent.py outputs.
    """

    MATCH_WEIGHT = 0.80
    CONFIDENCE_WEIGHT = 0.20

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def rank_candidates(
        self,
        matching_results: List[Any],
    ) -> RankingResult:
        """
        Rank candidate matches.

        Parameters
        ----------
        matching_results : List[Any]
            Results returned by MatchingAgent.

        Returns
        -------
        RankingResult
        """
        try:
            ranked: List[RankedCandidate] = []

            for result in matching_results:
                candidate = self._extract_candidate(result)

                match_score = self._safe_float(
                    candidate.get("match_score", 0.0)
                )

                confidence_score = self._extract_confidence(result)

                final_score = (
                    self.MATCH_WEIGHT * match_score
                    + self.CONFIDENCE_WEIGHT * confidence_score
                )

                ranked.append(
                    RankedCandidate(
                        candidate_id=str(
                            candidate.get("candidate_id", "unknown")
                        ),
                        candidate_name=str(
                            candidate.get("candidate_name", "Unknown")
                        ),
                        rank=0,
                        final_score=round(final_score, 2),
                        confidence_score=round(
                            confidence_score,
                            2,
                        ),
                        recommendation=str(
                            candidate.get(
                                "recommendation",
                                "Review Candidate",
                            )
                        ),
                        strengths=list(
                            candidate.get("strengths", [])
                        ),
                        weaknesses=list(
                            candidate.get("weaknesses", [])
                        ),
                    )
                )

            ranked.sort(
                key=lambda x: x.final_score,
                reverse=True,
            )

            for idx, candidate in enumerate(ranked, start=1):
                candidate.rank = idx

            ranking_confidence = (
                self._calculate_ranking_confidence(
                    ranked
                )
            )

            logger.info(
                "Ranked %s candidates.",
                len(ranked),
            )

            return RankingResult(
                ranked_candidates=ranked,
                total_candidates=len(ranked),
                ranking_confidence=round(
                    ranking_confidence,
                    2,
                ),
            )

        except Exception as exc:
            logger.exception(
                "Ranking failed: %s",
                exc,
            )
            raise

    def get_top_candidates(
        self,
        ranking_result: RankingResult,
        top_k: int = 10,
    ) -> List[RankedCandidate]:
        """
        Return top K ranked candidates.
        """
        return ranking_result.ranked_candidates[: max(1, top_k)]

    def filter_candidates(
        self,
        matching_results: List[Any],
        minimum_score: float,
    ) -> List[Any]:
        """
        Filter candidate matches by minimum match score.
        """
        filtered: List[Any] = []

        for result in matching_results:
            candidate = self._extract_candidate(result)

            score = self._safe_float(
                candidate.get("match_score", 0.0)
            )

            if score >= minimum_score:
                filtered.append(result)

        return filtered

    def find_candidate(
        self,
        ranking_result: RankingResult,
        candidate_id: str,
    ) -> Optional[RankedCandidate]:
        """
        Lookup candidate by ID.
        """
        for candidate in ranking_result.ranked_candidates:
            if candidate.candidate_id == candidate_id:
                return candidate

        return None

    def generate_ranking_summary(
        self,
        ranking_result: RankingResult,
        top_n: int = 3,
    ) -> str:
        """
        Generate recruiter-facing ranking summary.
        """
        if not ranking_result.ranked_candidates:
            return "No candidates available for ranking."

        top_candidates = ranking_result.ranked_candidates[:top_n]

        avg_top_score = float(
            np.mean(
                [c.final_score for c in top_candidates]
            )
        )

        return (
            f"Top {len(top_candidates)} candidates "
            f"demonstrate strong alignment with the "
            f"job requirements and achieve an average "
            f"score of {avg_top_score:.1f}. "
            f"They significantly outperform the "
            f"remaining applicant pool."
        )

    def get_statistics(
        self,
        ranking_result: RankingResult,
    ) -> Dict[str, float]:
        """
        Compute ranking statistics.
        """
        scores = [
            candidate.final_score
            for candidate in ranking_result.ranked_candidates
        ]

        if not scores:
            return {
                "mean_final_score": 0.0,
                "median_final_score": 0.0,
                "max_final_score": 0.0,
                "min_final_score": 0.0,
                "std_final_score": 0.0,
            }

        arr = np.asarray(scores, dtype=float)

        return {
            "mean_final_score": round(
                float(np.mean(arr)),
                2,
            ),
            "median_final_score": round(
                float(np.median(arr)),
                2,
            ),
            "max_final_score": round(
                float(np.max(arr)),
                2,
            ),
            "min_final_score": round(
                float(np.min(arr)),
                2,
            ),
            "std_final_score": round(
                float(np.std(arr)),
                2,
            ),
        }

    # -----------------------------------------------------------------
    # Internal Helpers
    # -----------------------------------------------------------------

    def _extract_candidate(
        self,
        result: Any,
    ) -> Dict[str, Any]:
        """
        Extract match payload.
        """
        if isinstance(result, dict):
            return result.get("match", result)

        if hasattr(result, "match"):
            return vars(result.match)

        return vars(result)

    def _extract_confidence(
        self,
        result: Any,
    ) -> float:
        """
        Extract confidence score safely.
        """
        if isinstance(result, dict):
            return self._safe_float(
                result.get(
                    "confidence_score",
                    50.0,
                )
            )

        return self._safe_float(
            getattr(
                result,
                "confidence_score",
                50.0,
            )
        )

    def _calculate_ranking_confidence(
        self,
        ranked: List[RankedCandidate],
    ) -> float:
        """
        Estimate ranking confidence.

        Based on:
        - Average confidence score
        - Score separation
        - Ranking stability
        """
        if not ranked:
            return 0.0

        confidence_scores = np.asarray(
            [
                candidate.confidence_score
                for candidate in ranked
            ],
            dtype=float,
        )

        avg_confidence = float(
            np.mean(confidence_scores)
        )

        final_scores = np.asarray(
            [
                candidate.final_score
                for candidate in ranked
            ],
            dtype=float,
        )

        if len(final_scores) > 1:
            score_separation = float(
                np.mean(
                    np.abs(
                        np.diff(
                            np.sort(final_scores)[::-1]
                        )
                    )
                )
            )
        else:
            score_separation = 100.0

        stability = max(
            0.0,
            100.0 - float(np.std(final_scores)),
        )

        ranking_confidence = (
            0.50 * avg_confidence
            + 0.25 * min(
                score_separation * 5,
                100,
            )
            + 0.25 * stability
        )

        return self._clip_score(
            ranking_confidence
        )

    @staticmethod
    def _safe_float(
        value: Any,
        default: float = 0.0,
    ) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _clip_score(
        score: float,
    ) -> float:
        return float(
            np.clip(score, 0.0, 100.0)
        )


# ---------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------


if __name__ == "__main__":

    sample_matches = [
        {
            "match": {
                "candidate_id": "C001",
                "candidate_name": "Alice Johnson",
                "match_score": 94,
                "recommendation": "Strong Match",
                "strengths": [
                    "Strong skill alignment",
                    "Cloud expertise",
                ],
                "weaknesses": [
                    "Minor certification gap"
                ],
            },
            "confidence_score": 92,
        },
        {
            "match": {
                "candidate_id": "C002",
                "candidate_name": "Bob Smith",
                "match_score": 82,
                "recommendation": "Good Match",
                "strengths": [
                    "Relevant experience"
                ],
                "weaknesses": [
                    "Missing Kubernetes"
                ],
            },
            "confidence_score": 85,
        },
        {
            "match": {
                "candidate_id": "C003",
                "candidate_name": "Carol Davis",
                "match_score": 75,
                "recommendation": "Good Match",
                "strengths": [
                    "Strong integrity"
                ],
                "weaknesses": [
                    "Domain mismatch"
                ],
            },
            "confidence_score": 78,
        },
        {
            "match": {
                "candidate_id": "C004",
                "candidate_name": "David Wilson",
                "match_score": 61,
                "recommendation": "Moderate Match",
                "strengths": [
                    "Behavior score"
                ],
                "weaknesses": [
                    "Limited experience"
                ],
            },
            "confidence_score": 70,
        },
    ]

    agent = RankingAgent()

    ranking = agent.rank_candidates(
        sample_matches
    )

    print("\n=== FINAL RANKING ===\n")

    for candidate in ranking.ranked_candidates:
        print(
            f"Rank {candidate.rank} | "
            f"{candidate.candidate_name} | "
            f"Score={candidate.final_score:.2f} | "
            f"{candidate.recommendation}"
        )

    print("\n=== TOP CANDIDATES ===\n")

    for candidate in agent.get_top_candidates(
        ranking,
        top_k=3,
    ):
        print(
            f"{candidate.rank}. "
            f"{candidate.candidate_name} "
            f"({candidate.final_score:.2f})"
        )

    print("\n=== RANKING SUMMARY ===\n")
    print(
        agent.generate_ranking_summary(
            ranking
        )
    )

    print("\n=== STATISTICS ===\n")
    print(
        agent.get_statistics(
            ranking
        )
    )

    print("\n=== RANKING CONFIDENCE ===\n")
    print(
        f"{ranking.ranking_confidence:.2f}"
    )