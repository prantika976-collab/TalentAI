"""
final_ranker.py

Production-quality master ranking engine for the
TalentMatch AI Candidate Ranking System.

Purpose
-------
Combines all scoring modules into a unified recruiter-facing
ranking score.

Main Recruiter Question
-----------------------
"Which candidates should be shortlisted first?"

Output
------
Final Ranking Score (0-100)

"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from statistics import mean, median
from typing import Dict, List, Optional

import numpy as np

try:
    from candidate_parser import CandidateProfile
except ImportError:
    CandidateProfile = dict

from embedding_generator import EmbeddingGenerator
from semantic_score import SemanticScorer
from skill_score import SkillScorer
from experience_score import ExperienceScorer
from behavior_score import BehaviorScorer
from integrity_score import IntegrityScorer

# ---------------------------------------------------------------------
# Logging Configuration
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
# Weight Configuration
# ---------------------------------------------------------------------

SEMANTIC_WEIGHT = 0.30
SKILL_WEIGHT = 0.30
EXPERIENCE_WEIGHT = 0.20
BEHAVIOR_WEIGHT = 0.10
INTEGRITY_WEIGHT = 0.10

# ---------------------------------------------------------------------
# Result Model
# ---------------------------------------------------------------------


@dataclass(slots=True)
class FinalRankResult:
    """
    Final recruiter-facing ranking result.

    Attributes
    ----------
    candidate_id : str
        Candidate identifier.

    final_score : float
        Overall ranking score.

    semantic_score : float
        Semantic relevance score.

    skill_score : float
        Skill match score.

    experience_score : float
        Experience match score.

    behavior_score : float
        Behavior score.

    integrity_score : float
        Integrity score.

    rank : int
        Assigned ranking position.
    """

    candidate_id: str
    final_score: float
    semantic_score: float
    skill_score: float
    experience_score: float
    behavior_score: float
    integrity_score: float
    rank: int = 0


# ---------------------------------------------------------------------
# Final Ranker
# ---------------------------------------------------------------------


class FinalRanker:
    """
    Master recruiter ranking engine.

    Combines:

    - Semantic Relevance
    - Skill Match
    - Experience Match
    - Behavioral Signals
    - Integrity Signals

    into a single ranking score.
    """

    def __init__(
        self,
        embedding_generator: Optional[
            EmbeddingGenerator
        ] = None,
    ) -> None:
        """
        Initialize ranking pipeline.

        Parameters
        ----------
        embedding_generator :
            Shared embedding generator.
        """

        self.embedding_generator = (
            embedding_generator
            or EmbeddingGenerator()
        )

        self.semantic_scorer = (
            SemanticScorer(
                self.embedding_generator
            )
        )

        self.skill_scorer = (
            SkillScorer()
        )

        self.experience_scorer = (
            ExperienceScorer()
        )

        self.behavior_scorer = (
            BehaviorScorer()
        )

        self.integrity_scorer = (
            IntegrityScorer()
        )

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def score_candidate(
        self,
        candidate: CandidateProfile,
        job_description: str,
    ) -> FinalRankResult:
        """
        Score a single candidate.

        Parameters
        ----------
        candidate : CandidateProfile

        job_description : str

        Returns
        -------
        FinalRankResult
        """

        self._validate_job_description(
            job_description
        )

        try:
            semantic_result = (
                self.semantic_scorer
                .score_candidate(
                    candidate,
                    job_description,
                )
            )

            skill_result = (
                self.skill_scorer
                .score_candidate(
                    candidate,
                    job_description,
                )
            )

            experience_result = (
                self.experience_scorer
                .score_candidate(
                    candidate,
                    job_description,
                )
            )

            behavior_result = (
                self.behavior_scorer
                .score_candidate(
                    candidate
                )
            )

            integrity_result = (
                self.integrity_scorer
                .score_candidate(
                    candidate
                )
            )

            final_score = (
                semantic_result.semantic_score
                * SEMANTIC_WEIGHT
                + skill_result.skill_score
                * SKILL_WEIGHT
                + experience_result
                .experience_score
                * EXPERIENCE_WEIGHT
                + behavior_result
                .behavior_score
                * BEHAVIOR_WEIGHT
                + integrity_result
                .integrity_score
                * INTEGRITY_WEIGHT
            )

            return FinalRankResult(
                candidate_id=(
                    semantic_result
                    .candidate_id
                ),
                final_score=round(
                    final_score,
                    2,
                ),
                semantic_score=round(
                    semantic_result
                    .semantic_score,
                    2,
                ),
                skill_score=round(
                    skill_result
                    .skill_score,
                    2,
                ),
                experience_score=round(
                    experience_result
                    .experience_score,
                    2,
                ),
                behavior_score=round(
                    behavior_result
                    .behavior_score,
                    2,
                ),
                integrity_score=round(
                    integrity_result
                    .integrity_score,
                    2,
                ),
            )

        except Exception as exc:
            logger.exception(
                "Failed to score candidate."
            )

            raise RuntimeError(
                "Final ranking score failed."
            ) from exc

    def score_candidates(
        self,
        candidates: List[
            CandidateProfile
        ],
        job_description: str,
    ) -> List[FinalRankResult]:
        """
        Score multiple candidates.

        Parameters
        ----------
        candidates : List[CandidateProfile]

        job_description : str

        Returns
        -------
        List[FinalRankResult]
        """

        self._validate_job_description(
            job_description
        )

        if not candidates:
            return []

        logger.info(
            "Scoring %s candidates.",
            len(candidates),
        )

        semantic_results = (
            self.semantic_scorer
            .score_candidates(
                candidates,
                job_description,
            )
        )

        skill_results = (
            self.skill_scorer
            .score_candidates(
                candidates,
                job_description,
            )
        )

        experience_results = (
            self.experience_scorer
            .score_candidates(
                candidates,
                job_description,
            )
        )

        behavior_results = (
            self.behavior_scorer
            .score_candidates(
                candidates
            )
        )

        integrity_results = (
            self.integrity_scorer
            .score_candidates(
                candidates
            )
        )

        semantic_map = {
            r.candidate_id: r
            for r in semantic_results
        }

        skill_map = {
            r.candidate_id: r
            for r in skill_results
        }

        experience_map = {
            r.candidate_id: r
            for r in experience_results
        }

        behavior_map = {
            r.candidate_id: r
            for r in behavior_results
        }

        integrity_map = {
            r.candidate_id: r
            for r in integrity_results
        }

        results: List[
            FinalRankResult
        ] = []

        for candidate in candidates:

            candidate_id = (
                self._get_candidate_id(
                    candidate
                )
            )

            semantic = semantic_map[
                candidate_id
            ]

            skill = skill_map[
                candidate_id
            ]

            experience = (
                experience_map[
                    candidate_id
                ]
            )

            behavior = (
                behavior_map[
                    candidate_id
                ]
            )

            integrity = (
                integrity_map[
                    candidate_id
                ]
            )

            final_score = (
                semantic.semantic_score
                * SEMANTIC_WEIGHT
                + skill.skill_score
                * SKILL_WEIGHT
                + experience
                .experience_score
                * EXPERIENCE_WEIGHT
                + behavior
                .behavior_score
                * BEHAVIOR_WEIGHT
                + integrity
                .integrity_score
                * INTEGRITY_WEIGHT
            )

            results.append(
                FinalRankResult(
                    candidate_id=
                    candidate_id,
                    final_score=round(
                        final_score,
                        2,
                    ),
                    semantic_score=
                    semantic
                    .semantic_score,
                    skill_score=
                    skill.skill_score,
                    experience_score=
                    experience
                    .experience_score,
                    behavior_score=
                    behavior
                    .behavior_score,
                    integrity_score=
                    integrity
                    .integrity_score,
                )
            )

        return results

    def rank_candidates(
        self,
        candidates: List[
            CandidateProfile
        ],
        job_description: str,
    ) -> List[FinalRankResult]:
        """
        Rank candidates.

        Parameters
        ----------
        candidates : List[CandidateProfile]

        job_description : str

        Returns
        -------
        List[FinalRankResult]
        """

        results = self.score_candidates(
            candidates,
            job_description,
        )

        ranked_results = sorted(
            results,
            key=lambda result:
            result.final_score,
            reverse=True,
        )

        for rank, result in enumerate(
            ranked_results,
            start=1,
        ):
            result.rank = rank

        return ranked_results

    def get_statistics(
        self,
        results: List[
            FinalRankResult
        ],
    ) -> Dict[str, float]:
        """
        Generate ranking statistics.

        Parameters
        ----------
        results : List[FinalRankResult]

        Returns
        -------
        Dict[str, float]
        """

        if not results:
            return {
                "mean_score": 0.0,
                "median_score": 0.0,
                "max_score": 0.0,
                "min_score": 0.0,
                "std_score": 0.0,
            }

        scores = [
            result.final_score
            for result in results
        ]

        return {
            "mean_score":
                round(mean(scores), 2),
            "median_score":
                round(median(scores), 2),
            "max_score":
                round(max(scores), 2),
            "min_score":
                round(min(scores), 2),
            "std_score":
                round(
                    float(
                        np.std(scores)
                    ),
                    2,
                ),
        }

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

        if not isinstance(
            job_description,
            str,
        ):
            raise TypeError(
                "job_description must be a string."
            )

        if not job_description.strip():
            raise ValueError(
                "job_description cannot be empty."
            )

    # -----------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------

    @staticmethod
    def _get_candidate_id(
        candidate: CandidateProfile,
    ) -> str:
        """
        Extract candidate ID safely.
        """

        if isinstance(
            candidate,
            dict,
        ):
            return str(
                candidate.get(
                    "candidate_id",
                    "unknown",
                )
            )

        return str(
            getattr(
                candidate,
                "candidate_id",
                "unknown",
            )
        )


# ---------------------------------------------------------------------
# Example Usage
# ---------------------------------------------------------------------

if __name__ == "__main__":

    candidates = [
        {
            "candidate_id": "C001",
            "profile": {
                "years_of_experience": 8,
                "current_title":
                    "Senior Backend Engineer",
                "current_industry":
                    "Cloud",
            },
            "skills": [
                {
                    "name": "Python",
                    "proficiency": "expert",
                    "endorsements": 40,
                    "duration_months": 72,
                },
                {
                    "name": "FastAPI",
                    "proficiency": "advanced",
                    "endorsements": 25,
                    "duration_months": 36,
                },
            ],
            "career_history": [
                {
                    "title":
                        "Software Engineer",
                    "duration_months": 24,
                    "industry": "Cloud",
                    "company_size":
                        "1001-5000",
                },
                {
                    "title":
                        "Senior Backend Engineer",
                    "duration_months": 48,
                    "industry": "Cloud",
                    "company_size":
                        "5001-10000",
                },
            ],
            "behavioral_signals": {
                "profile_completion": 95,
                "assessment_completion": 100,
                "response_rate": 90,
                "application_consistency": 92,
                "engagement_score": 88,
                "communication_score": 91,
            },
            "integrity_signals": {
                "profile_verified": 100,
                "identity_verified": 100,
                "resume_consistency": 95,
                "assessment_integrity": 98,
                "activity_trust_score": 90,
                "anomaly_risk": 5,
            },
        },
        {
            "candidate_id": "C002",
            "profile": {
                "years_of_experience": 4,
                "current_title":
                    "Software Engineer",
                "current_industry":
                    "IT Services",
            },
            "skills": [
                {
                    "name": "Java",
                    "proficiency": "expert",
                    "endorsements": 35,
                    "duration_months": 60,
                }
            ],
            "career_history": [
                {
                    "title":
                        "Software Engineer",
                    "duration_months": 36,
                    "industry":
                        "IT Services",
                    "company_size":
                        "201-500",
                }
            ],
            "behavioral_signals": {
                "profile_completion": 70,
                "assessment_completion": 75,
                "response_rate": 72,
                "application_consistency": 78,
                "engagement_score": 65,
                "communication_score": 68,
            },
            "integrity_signals": {
                "profile_verified": 80,
                "identity_verified": 75,
                "resume_consistency": 82,
                "assessment_integrity": 78,
                "activity_trust_score": 70,
                "anomaly_risk": 20,
            },
        },
    ]

    job_description = """
    Looking for a Senior Backend Engineer
    with Python, FastAPI, PostgreSQL,
    AWS and Cloud experience.

    Minimum 5+ years experience.
    """

    ranker = FinalRanker()

    ranked_results = (
        ranker.rank_candidates(
            candidates,
            job_description,
        )
    )

    print(
        "\n"
        + "=" * 60
    )
    print(
        " TALENTMATCH RECRUITER LEADERBOARD "
    )
    print(
        "=" * 60
    )

    for result in ranked_results:

        print(
            f"\nRank #{result.rank}"
        )

        print(
            f"Candidate: "
            f"{result.candidate_id}"
        )

        print(
            f"Final Score: "
            f"{result.final_score:.2f}"
        )

        print(
            f"Semantic: "
            f"{result.semantic_score:.2f}"
        )

        print(
            f"Skills: "
            f"{result.skill_score:.2f}"
        )

        print(
            f"Experience: "
            f"{result.experience_score:.2f}"
        )

        print(
            f"Behavior: "
            f"{result.behavior_score:.2f}"
        )

        print(
            f"Integrity: "
            f"{result.integrity_score:.2f}"
        )

        print("-" * 60)

    print(
        "\nStatistics\n"
    )

    print(
        ranker.get_statistics(
            ranked_results
        )
    )